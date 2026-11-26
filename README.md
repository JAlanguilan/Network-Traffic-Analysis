# Network-Traffic-Analysis

Multi-Class and Hierarchical Classification for Network Traffic Data

Description
-----------
Machine learning pipeline designed to handle multi-class classification and hierarchical binary classification tasks for Machine Learning-based dataset, MachineLearingCVE. 
It leverages Python libraries like Pandas, Scikit-learn, and Imbalanced-learn to:

    1. Load and Clean Data: Strip unnecessary columns, clean NaN values, and ensure usable formats.
    2. Multi-Class Classification: Train and evaluate MLP and Random Forest classifiers.
    3. Data Resampling: Address class imbalance using Random Under-Sampling.
    4. Hierarchical Classification:
        - Binary Classification (Benign vs. Malicious).
        - Malicious Multi-Class Classification


Project Structure
-----------------


|-- Scripts/    

    |-- helpers.py                  # Data loading, cleaning, and splitting utilities

    |-- multiclass_classification.py # Multi-class training, testing, and resampling

    |-- main.py                     # Main script to process all tasks

    |-- report.py                   # Builds the formatted PDF report (tables + confusion-matrix heatmaps)

|-- process.log                 # Log file generated during execution

|-- results.json                # Evaluation results (accuracy, metrics, etc.)

|-- results.pdf                 # Formatted PDF report containing all results

|-- README.txt                  # Project documentation


Dependencies
------------
Python (>=3.7)
pandas
numpy
scikit-learn
imbalanced-learn
matplotlib
seaborn
reportlab (for pdf generation)

You can install them using:
pip install pandas numpy scikit-learn imbalanced-learn matplotlib seaborn reportlab


How to use
-----------

Download the dataset from https://osf.io/h7zjw/ (the files were too large to upload to GitHub)

Add the CSV files to a folder named MachineLearningCVE in the project root (next to the Scripts folder).

Run the Script from the project root (the scripts import each other as the `Scripts` package):
    - python -m Scripts.main

Rebuild only the PDF from an existing results.json (no retraining):
    - python -m Scripts.report results.json results.pdf

- The script will process every *.pcap_ISCX.csv file in the folder (other CSVs are ignored), then all of them merged into one combined dataset (set RUN_COMBINED = False in main.py to skip this).
- Files containing only one class (e.g. Monday-WorkingHours, which is all BENIGN) are skipped for per-file analysis but still included in the combined dataset.
- Logs will be saved to process.log.
- Results will be saved to results.json.

Review Results:
    - Classification results (accuracy, precision, recall, F1-score) will be printed to the console.
    - Summarized results will be logged and saved into results.json.
    - A formatted PDF report summarizing all evaluation results



Tasks Performed
---------------
All tasks use a stratified 80/20 train/test split. The MLP is trained on standardised
features (StandardScaler fitted on the training split only, with early stopping);
Random Forest uses the raw features.

1. Direct Multi-Class Classification:
    - Trains MLPClassifier and RandomForestClassifier.
    - Prints accuracy, classification report, and confusion matrix.
2. Multi-Class Classification with Resampling:
    - Balances the training split only using Random Under-Sampling; the test split keeps the real class distribution.
    - Re-trains and evaluates models.
3. Hierarchical Classification:
    - Stage 1, Binary Classification: Distinguishes "Benign" vs. "Malicious".
    - Stage 2, Attack Type: Multi-class model trained only on malicious samples (run when a dataset has 2+ attack types).
    - End-to-End: test rows flagged Malicious by stage 1 are classified by stage 2, and the final labels are scored against the original labels.


Outputs
-------
1. Console Outputs:
    - Accuracy, confusion matrices, and detailed classification reports for each task and model.
2. Log file process.log
    - Contains records of all processed files, tasks, and evaluation results.
3. Results: results.json and results.pdf
    - Structured JSON and a PDF file containing the accuracy, classification metrics, and confusion matrices.
    - Note: results.json will contain evaluation metrics for all tasks (Direct Multi-Class, Resampled Multi-Class, and the three hierarchical results) for each model (MLP, RF). It is rewritten on every run.


Notes
-----
- Input CSV files must include a "Label" column for target classification.
- Missing values (NaN/Inf) are replaced with column means.
- Random seed is set for reproducibility.

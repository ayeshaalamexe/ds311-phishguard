Data Lead (Ayesha): data cleaning, EDA, leakage scan, baseline classifiers
Notebook: notebooks/02_data_lead.ipynb (runs top to bottom in Colab, seed 42). Outputs are in results/ and images/.

Method (PhiUSIIL, UCI id 967; 235,795 rows, 55 columns):

Cleaning: no missing values; removed 425 duplicate URLs so the same URL cannot be in train and test (none had conflicting labels). This left 235,370 rows and 50 numeric features.
Split: stratified 70% train / 15% validation / 15% test, so the phishing share is 0.427 in all three sets (train_set.csv, validation_set.csv, test_set.csv).
EDA: class balance, feature means for phishing vs legitimate, histograms, correlation heatmap, and a Mann-Whitney test on URL length (images/).
Leakage scan: each numeric feature alone in a depth-3 decision tree, 5-fold CV on train data only; a feature with ROC-AUC above 0.95 on its own is a suspect (results/data_lead_leakage_scan_top15.csv).
Feature groups: all 50, 43 without suspects, and 19 URL-only features (data_dictionary.csv).
Baselines: decision tree (max depth 5) and Gaussian Naive Bayes, tuned and compared on validation only; the test set was used once at the end (results/data_lead_model_comparison.csv).
Main results:

Classes: 57.3% legitimate and 42.7% phishing, so always guessing the bigger class gives 57.3% accuracy.
Phishing URLs are longer (median 34 vs 26, Mann-Whitney p < 0.001, effect size 0.732), have more digits (4.3 vs 0.05 on average) and are less often HTTPS (49% vs 100%).
Only 2 feature pairs correlate 0.9 (URLLength with NoOfLettersInURL, and DomainTitleMatchScore with URLTitleMatchScore).
Leakage: 7 suspects found (URLSimilarityIndex 0.9960 alone, LineOfCode, NoOfExternalRef, NoOfImage, NoOfJS, NoOfSelfRef, NoOfCSS). With all 50 features, the tree gets AUC 1.000 and 0 errors on validation, so I do not trust it. Without the suspects, AUC is 0.9953, and URL-only is 0.9909 (results/data_lead_leakage_check.csv).
Dropping IsHTTPS makes the URL-only tree fall from AUC 0.9909 to 0.8553, so part of the score is a shortcut.
Validation, URL-only 19 features: decision tree AUC 0.9908 and phishing recall 0.9634; Naive Bayes AUC 0.9892 and phishing recall 0.8268.
Naive Bayes with 43 features catches only 40.6% of phishing (AUC 0.9015), so URL-only is better for it.
Final test (decision tree, URL-only, run once, 35,306 URLs): accuracy 0.9811, phishing recall 0.9619, ROC-AUC 0.9902. This is about 38 missed phishing URLs and 4.5 false alarms per 1,000.
Saved outputs: clean_data.csv, the train/validation/test CSVs, sample_5000.csv (5,000-row stratified sample of train), leakage_scan.csv and data_dictionary.csv.
Limitations: the dataset is easy (legitimate URLs are mostly short homepages), the 0.95 leakage cutoff was my own choice, and I did not test other cutoffs; the test result is from one split only, and the meaning column in data_dictionary.csv is still empty.
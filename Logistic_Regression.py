import pandas as pd
from imblearn.under_sampling import RandomUnderSampler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from IPython.display import display

# -----------------------------
# 1. Load datasets
# -----------------------------
raw1 = pd.read_csv('/Users/adityaujawane/AI Model /urldata.csv')
raw2 = pd.read_csv('/Users/adityaujawane/AI Model /malicious_phish.csv')

# -----------------------------
# 2. Normalize labels in raw2
# -----------------------------
mal_map = {
    'phishing': 'malicious',
    'defacement': 'malicious',
    'malware': 'malicious',
}
raw2['type'] = raw2['type'].replace(mal_map)

bin_map = {'malicious': 1, 'benign': 0}
raw2['result'] = raw2['type'].replace(bin_map)

# -----------------------------
# 3. Cleanup both datasets
# -----------------------------
# raw1 cleanup
raw1 = raw1.drop(['Unnamed: 0', 'label'], axis=1)

# raw2 cleanup
raw2 = raw2.drop(['type'], axis=1)

# -----------------------------
# 4. Merge into a single dataset: data
# -----------------------------
data = pd.concat([raw1, raw2], ignore_index=True)

# -----------------------------
# 5. Remove duplicates & NaN
# -----------------------------
data = data.drop_duplicates()
data = data.dropna()
data = data.reset_index(drop=True)

print("Class balance BEFORE undersampling:")
print(data['result'].value_counts(), "\n")

# -----------------------------
# 6. Balance dataset (undersampling)
# -----------------------------
rus = RandomUnderSampler(random_state=42)

X_url = data[['url']]
y = data['result']

X_balanced, y_balanced = rus.fit_resample(X_url, y)

data = pd.concat([X_balanced, y_balanced], axis=1)
data = data.reset_index(drop=True)

print("Class balance AFTER undersampling:")
print(data['result'].value_counts(), "\n")

# -----------------------------
# 7. Feature engineering
# -----------------------------
# Basic features
data['char'] = data['url'].str.len()

queries = data['url'].str.split('?').str[1]
parts = queries.str.split('&')
data['queries'] = parts.str.len().fillna(0).astype(int)

# Extra URL-based features
data['dot_count'] = data['url'].str.count(r'\.')
data['slash_count'] = data['url'].str.count(r'/')
data['dash_count'] = data['url'].str.count(r'-')
data['digit_count'] = data['url'].str.count(r'\d')
data['digit_group_count'] = data['url'].str.findall(r'\d+').str.len()

# Presence of IP address in URL
data['has_ip'] = data['url'].str.contains(r'\d+\.\d+\.\d+\.\d+', regex=True).astype(int)

# Suspicious TLDs
suspicious_tlds = ['.ru', '.tk', '.ml', '.ga', '.cf']
data['bad_tld'] = data['url'].apply(
    lambda u: int(any(tld in u for tld in suspicious_tlds))
)

# -----------------------------
# 8. Train / Val / Test split
# -----------------------------
feature_cols = [
    'char',
    'queries',
    'dot_count',
    'slash_count',
    'dash_count',
    'digit_count',
    'digit_group_count',
    'has_ip',
    'bad_tld'
]

X = data[feature_cols]
y = data['result']

# 80% train, 20% remainder (val + test), stratified
X_train, X_remainder, y_train, y_remainder = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Split remainder into 10% val, 10% test, stratified
X_validation, X_test, y_validation, y_test = train_test_split(
    X_remainder, y_remainder, test_size=0.5, random_state=42, stratify=y_remainder
)

print("Shapes:")
print("  X_train:", X_train.shape)
print("  X_val  :", X_validation.shape)
print("  X_test :", X_test.shape, "\n")

# -----------------------------
# 9. Optional: show combined dataset
# -----------------------------
display(data.head())

# -----------------------------
# 10. Hyperparameter tuning for Logistic Regression
# -----------------------------

# Pipeline: StandardScaler -> LogisticRegression
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', LogisticRegression(max_iter=5000, random_state=42))
])

# Hyperparameter grid
param_grid = {
    'clf__C': [0.01, 0.1, 1, 10, 100],
    'clf__solver': ['lbfgs', 'liblinear'],
}

# Use F1 score since it's good for malicious/benign detection
grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring='f1',
    cv=5,
    n_jobs=-1,
    verbose=1
)

print("🔍 Running GridSearchCV for Logistic Regression...")
grid_search.fit(X_train, y_train)

print("\n✅ Best hyperparameters found:")
print(grid_search.best_params_)
print(f"Best CV F1-score: {grid_search.best_score_:.4f}\n")

# Best model after tuning
best_model = grid_search.best_estimator_

# -----------------------------
# 11. Predictions with tuned model
# -----------------------------
train_pred = best_model.predict(X_train)
val_pred = best_model.predict(X_validation)
test_pred = best_model.predict(X_test)

# -----------------------------
# 12. Evaluation
# -----------------------------
print("📌 Accuracy:")
print(f"  Train: {accuracy_score(y_train, train_pred):.4f}")
print(f"  Validation: {accuracy_score(y_validation, val_pred):.4f}")
print(f"  Test: {accuracy_score(y_test, test_pred):.4f}")

print("\n📌 Classification Report (Test):")
print(classification_report(y_test, test_pred, target_names=['benign', 'malicious']))

print("\n📌 Confusion Matrix (Test):")
print(confusion_matrix(y_test, test_pred))

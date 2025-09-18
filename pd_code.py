# -*- coding: utf-8 -*-
"""
Created on Mon Aug 18 16:04:46 2025

@author: Elif
"""

#Import the necessary libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_selection import RFECV
from imblearn.over_sampling import RandomOverSampler
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.decomposition import PCA
from sklearn.metrics import make_scorer, f1_score
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression

#Load and inspect the data
df = pd.read_csv('parkinson_disease.csv')
print(df.head())
df.describe()

#Clean the data
print(df.isnull().sum().sum())
print(df['class'].value_counts())

#Restructure the dataset for further analysis
df = df.groupby('id').mean().reset_index()
df.drop('id', axis=1, inplace=True)

corr_matrix = df.drop('class', axis=1).corr().abs()
upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
to_drop = [column for column in upper_tri.columns if any(upper_tri[column] > 0.7)]
df = df.drop(to_drop, axis=1)
print(f"Dropped {len(to_drop)} correlated features. New shape: {df.shape}")


#Feature Selection. standardization, recursive feature elimination with cross-validation
from sklearn.preprocessing import MinMaxScaler
X = df.drop('class', axis=1)
Y = df['class']
scaler = MinMaxScaler()
X_norm = scaler.fit_transform(X)
estimator = LogisticRegression(max_iter=1000, solver='liblinear')
rfecv = RFECV(estimator=estimator, step=1, cv=5, scoring='f1', n_jobs=-1)
rfecv.fit(X_norm, Y)
filtered_columns = rfecv.support_
print(f"Optimal number of features: {rfecv.n_features_}")
selected_columns = X.columns[filtered_columns]
filtered_data = pd.DataFrame(X_norm[:, filtered_columns], columns=selected_columns, index=X.index)
filtered_data['class'] = Y
df = filtered_data
df.shape

X_selected = X_norm[:, rfecv.support_]  # Features after RFECV

# Apply Principal Component Analysis
pca = PCA(n_components=0.95)  # Retain 95% of variance
X_pca = pca.fit_transform(X_selected)
features = pd.DataFrame(X_pca)

# Print explained variance ratio
print("Explained variance ratio:", pca.explained_variance_ratio_.sum())
print("Number of components selected:", pca.n_components_)

# Update X_train, X_val for GridSearchCV (using PCA features)
X_train, X_val, Y_train, Y_val = train_test_split(features, Y, test_size=0.2, random_state=10)

# Handling Class Imbalance
ros = RandomOverSampler(sampling_strategy=1.0, random_state=0)
X_train_res, Y_train_res = ros.fit_resample(X_train, Y_train)
print("Resampled training shape:", X_train.shape)
print("Resampled class balance:", Y_train.value_counts())


#Model training and evaluation: Logistic Regression, XGBoost, Support Vector Classifier
from sklearn.metrics import roc_auc_score as ras

models = [LogisticRegression(class_weight='balanced'), XGBClassifier(), SVC(kernel='rbf', probability=True)] 
for model in models:
    model.fit(X_train_res, Y_train_res)
    print(f'{model} : ')

    train_probs = model.predict_proba(X_train_res)[:, 1]
    print('Training ROC AUC: ', ras(Y_train_res, train_probs))

    val_probs = model.predict_proba(X_val)[:, 1]
    print('Validation ROC AUC: ', ras(Y_val, val_probs))
    

#Analyzing model performance: Logistic Regression
from sklearn.metrics import ConfusionMatrixDisplay

ConfusionMatrixDisplay.from_estimator(models[0], X_val, Y_val)
plt.show()

from sklearn.metrics import classification_report, accuracy_score
print(classification_report(Y_val, models[0].predict(X_val))) 


#Model training and evaluation: k-Nearest Neighbor
from sklearn.neighbors import KNeighborsClassifier

param_grid = {
    'n_neighbors': range(1, 51),  # Test k from 1 to 50
    'weights': ['uniform', 'distance'],  # Weighting options
    'metric': ['euclidean', 'manhattan']  # Distance metrics
}

#Initialize kNN classifier
knn = KNeighborsClassifier()

#Initialize GridSearchCV and use f1 as scoring metric due to imbalance
grid_search = GridSearchCV(knn, param_grid, cv=5, scoring=make_scorer(f1_score), n_jobs=-1)

#Fit GridSearchCV on resampled training data
grid_search.fit(X_train_res, Y_train_res)

#Print results
print("Best parameters:", grid_search.best_params_)
print("Best cross-validation F1-score:", grid_search.best_score_)

#Evaluate on validation set
best_knn = grid_search.best_estimator_
val_score = best_knn.score(X_val, Y_val)
print("Validation set accuracy:", val_score)

#Detailed results
results = pd.DataFrame(grid_search.cv_results_)
print(results[['params', 'mean_test_score', 'std_test_score']].sort_values(by='mean_test_score', ascending=False).head())

best_knn.fit(X_train, Y_train)

#Predict on test set
y_pred = best_knn.predict(X_val)

#Evaluate the model
accuracy = accuracy_score(Y_val, y_pred)
print(f"Test Set Accuracy: {accuracy:.4f}")

#Detailed classification report
print("\nClassification Report:")
print(classification_report(Y_val, y_pred))

# Visualization: F1-Score vs. n_neighbors
results['n_neighbors'] = results['params'].apply(lambda x: x['n_neighbors'])
results['weights'] = results['params'].apply(lambda x: x['weights'])
results['metric'] = results['params'].apply(lambda x: x['metric'])

plt.figure(figsize=(12, 8))
for weights in results['weights'].unique():
    for metric in results['metric'].unique():
        subset = results[(results['weights'] == weights) & (results['metric'] == metric)]
        plt.plot(subset['n_neighbors'], subset['mean_test_score'], label=f"{weights}, {metric}", marker='o')
        plt.fill_between(subset['n_neighbors'], 
                         subset['mean_test_score'] - subset['std_test_score'],
                         subset['mean_test_score'] + subset['std_test_score'],
                         alpha=0.2)  # Shaded area for standard deviation

plt.axvline(x=grid_search.best_params_['n_neighbors'], color='r', linestyle='--', 
            label=f'Best k={grid_search.best_params_["n_neighbors"]}')
plt.xlabel('n_neighbors (k)')
plt.ylabel('Mean CV F1-Score')
plt.title('F1-Score vs. n_neighbors for Different Weights and Metrics\n(Shaded Area = ±1 Std Dev)')
plt.legend()
plt.grid(True)
plt.savefig('f1_vs_k_detailed.png')  # Save the plot
plt.show()
































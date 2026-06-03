import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import logging

logging.basicConfig(level=logging.INFO)

def eval_metrics(actual, pred, pred_proba):
    accuracy = accuracy_score(actual, pred)
    precision = precision_score(actual, pred, zero_division=0)
    recall = recall_score(actual, pred, zero_division=0)
    f1 = f1_score(actual, pred, zero_division=0)
    roc_auc = roc_auc_score(actual, pred_proba)
    return accuracy, precision, recall, f1, roc_auc

def train_models():
    # Load processed data
    df = pd.read_csv('../data/processed/processed_data.csv')
    
    X = df.drop(columns=['is_high_risk'])
    y = df['is_high_risk']
    
    # Train test split (Reproducible)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    mlflow.set_experiment("Credit_Risk_Scoring")
    
    # Model 1: Logistic Regression
    with mlflow.start_run(run_name="Logistic_Regression"):
        lr = LogisticRegression(random_state=42, max_iter=1000)
        param_grid = {'C': [0.1, 1, 10]}
        grid_search = GridSearchCV(lr, param_grid, cv=3, scoring='roc_auc')
        grid_search.fit(X_train, y_train)
        
        best_lr = grid_search.best_estimator_
        y_pred = best_lr.predict(X_test)
        y_pred_proba = best_lr.predict_proba(X_test)[:, 1]
        
        acc, prec, rec, f1, roc_auc = eval_metrics(y_test, y_pred, y_pred_proba)
        
        mlflow.log_params(grid_search.best_params_)
        mlflow.log_metrics({"accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "roc_auc": roc_auc})
        mlflow.sklearn.log_model(best_lr, "model")
        logging.info(f"LR Metrics: acc={acc:.3f}, roc_auc={roc_auc:.3f}")

    # Model 2: Random Forest
    with mlflow.start_run(run_name="Random_Forest"):
        rf = RandomForestClassifier(random_state=42)
        rf_param_grid = {'n_estimators': [50, 100], 'max_depth': [5, 10]}
        rf_grid = GridSearchCV(rf, rf_param_grid, cv=3, scoring='roc_auc')
        rf_grid.fit(X_train, y_train)
        
        best_rf = rf_grid.best_estimator_
        rf_pred = best_rf.predict(X_test)
        rf_pred_proba = best_rf.predict_proba(X_test)[:, 1]
        
        acc_rf, prec_rf, rec_rf, f1_rf, roc_auc_rf = eval_metrics(y_test, rf_pred, rf_pred_proba)
        
        mlflow.log_params(rf_grid.best_params_)
        mlflow.log_metrics({"accuracy": acc_rf, "precision": prec_rf, "recall": rec_rf, "f1": f1_rf, "roc_auc": roc_auc_rf})
        mlflow.sklearn.log_model(best_rf, "model", registered_model_name="CreditRisk_RandomForest")
        logging.info(f"RF Metrics: acc={acc_rf:.3f}, roc_auc={roc_auc_rf:.3f}")

if __name__ == "__main__":
    train_models()
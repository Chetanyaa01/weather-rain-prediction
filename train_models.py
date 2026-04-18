import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier, 
    AdaBoostClassifier, ExtraTreesClassifier, VotingClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
import xgboost as xgb
import lightgbm as lgb
import catboost as cb
import joblib
import warnings
warnings.filterwarnings('ignore')

class WeatherRainPredictor:
    def __init__(self):
        self.models = {}
        self.scaler = StandardScaler()
        self.best_model = None
        self.feature_columns = None
        
    def load_data(self, filename='weather_data.csv'):
        """Load and prepare data"""
        df = pd.read_csv(filename)
        
        # Feature columns (excluding target)
        self.feature_columns = [col for col in df.columns if col != 'rain']
        X = df[self.feature_columns]
        y = df['rain']
        
        return X, y
    
    def prepare_features(self, X):
        """Scale features"""
        return self.scaler.fit_transform(X)
    
    def train_all_models(self, X_train, y_train, X_test, y_test):
        """Train multiple ML models and compare performance"""
        
        models_dict = {
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
            'Decision Tree': DecisionTreeClassifier(random_state=42),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
            'AdaBoost': AdaBoostClassifier(n_estimators=100, random_state=42),
            'Extra Trees': ExtraTreesClassifier(n_estimators=100, random_state=42),
            'K-Neighbors': KNeighborsClassifier(n_neighbors=5),
            'SVM': SVC(probability=True, random_state=42),
            'Naive Bayes': GaussianNB(),
            'Neural Network': MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=1000, random_state=42),
            'XGBoost': xgb.XGBClassifier(n_estimators=100, random_state=42, use_label_encoder=False, eval_metric='logloss'),
            'LightGBM': lgb.LGBMClassifier(n_estimators=100, random_state=42, verbose=-1),
            'CatBoost': cb.CatBoostClassifier(n_estimators=100, random_state=42, verbose=0)
        }
        
        results = []
        
        for name, model in models_dict.items():
            print(f"Training {name}...")
            try:
                # Train model
                model.fit(X_train, y_train)
                
                # Make predictions
                y_pred = model.predict(X_test)
                y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
                
                # Calculate metrics
                accuracy = accuracy_score(y_test, y_pred)
                precision = precision_score(y_test, y_pred)
                recall = recall_score(y_test, y_pred)
                f1 = f1_score(y_test, y_pred)
                
                # Calculate AUC if probabilities available
                auc = roc_auc_score(y_test, y_pred_proba) if y_pred_proba is not None else None
                
                # Cross-validation score
                cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
                
                results.append({
                    'Model': name,
                    'Accuracy': accuracy,
                    'Precision': precision,
                    'Recall': recall,
                    'F1-Score': f1,
                    'AUC-ROC': auc,
                    'CV Mean': cv_scores.mean(),
                    'CV Std': cv_scores.std()
                })
                
                # Store model
                self.models[name] = model
                
            except Exception as e:
                print(f"Error training {name}: {str(e)}")
                continue
        
        # Create results dataframe
        results_df = pd.DataFrame(results)
        results_df = results_df.sort_values('Accuracy', ascending=False)
        
        # Find best model
        best_model_name = results_df.iloc[0]['Model']
        self.best_model = self.models[best_model_name]
        
        return results_df
    
    def create_ensemble_model(self, X_train, y_train):
        """Create voting ensemble from top models"""
        
        top_models = [
            ('rf', RandomForestClassifier(n_estimators=100, random_state=42)),
            ('xgb', xgb.XGBClassifier(n_estimators=100, random_state=42, use_label_encoder=False, eval_metric='logloss')),
            ('lgb', lgb.LGBMClassifier(n_estimators=100, random_state=42, verbose=-1)),
            ('gb', GradientBoostingClassifier(n_estimators=100, random_state=42))
        ]
        
        ensemble = VotingClassifier(estimators=top_models, voting='soft')
        ensemble.fit(X_train, y_train)
        
        self.models['Voting Ensemble'] = ensemble
        return ensemble
    
    def hyperparameter_tuning(self, X_train, y_train):
        """Perform hyperparameter tuning for best models"""
        
        print("\nPerforming hyperparameter tuning...")
        
        # Random Forest tuning
        rf_params = {
            'n_estimators': [100, 200],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5, 10]
        }
        
        rf_grid = GridSearchCV(
            RandomForestClassifier(random_state=42),
            rf_params,
            cv=3,
            scoring='accuracy',
            n_jobs=-1
        )
        
        rf_grid.fit(X_train, y_train)
        self.models['Random Forest (Tuned)'] = rf_grid.best_estimator_
        print(f"Best RF params: {rf_grid.best_params_}")
        
        return rf_grid.best_estimator_
    
    def save_models(self):
        """Save trained models and scaler"""
        for name, model in self.models.items():
            joblib.dump(model, f'models/{name.lower().replace(" ", "_")}.pkl')
        
        joblib.dump(self.scaler, 'models/scaler.pkl')
        joblib.dump(self.feature_columns, 'models/feature_columns.pkl')
        print("\nModels saved successfully!")
    
    def load_models(self, model_name='Random Forest'):
        """Load specific model"""
        model_path = f'models/{model_name.lower().replace(" ", "_")}.pkl'
        self.best_model = joblib.load(model_path)
        self.scaler = joblib.load('models/scaler.pkl')
        self.feature_columns = joblib.load('models/feature_columns.pkl')
        return self.best_model

def main():
    # Initialize predictor
    predictor = WeatherRainPredictor()
    
    # Load data
    print("Loading data...")
    X, y = predictor.load_data('weather_data.csv')
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale features
    X_train_scaled = predictor.scaler.fit_transform(X_train)
    X_test_scaled = predictor.scaler.transform(X_test)
    
    # Train all models
    print("\n" + "="*60)
    print("TRAINING ALL MODELS")
    print("="*60)
    results = predictor.train_all_models(X_train_scaled, y_train, X_test_scaled, y_test)
    
    # Display results
    print("\n" + "="*60)
    print("MODEL COMPARISON RESULTS")
    print("="*60)
    print(results.to_string(index=False))
    
    # Create ensemble model
    print("\n" + "="*60)
    print("CREATING ENSEMBLE MODEL")
    print("="*60)
    ensemble = predictor.create_ensemble_model(X_train_scaled, y_train)
    
    # Evaluate ensemble
    y_pred_ensemble = ensemble.predict(X_test_scaled)
    ensemble_accuracy = accuracy_score(y_test, y_pred_ensemble)
    print(f"Ensemble Model Accuracy: {ensemble_accuracy:.4f}")
    
    # Hyperparameter tuning
    best_tuned = predictor.hyperparameter_tuning(X_train_scaled, y_train)
    y_pred_tuned = best_tuned.predict(X_test_scaled)
    tuned_accuracy = accuracy_score(y_test, y_pred_tuned)
    print(f"Tuned Model Accuracy: {tuned_accuracy:.4f}")
    
    # Save all models
    predictor.save_models()
    
    # Save results to CSV
    results.to_csv('model_comparison_results.csv', index=False)
    print("\nResults saved to 'model_comparison_results.csv'")
    
    # Feature importance for tree-based models
    if hasattr(predictor.best_model, 'feature_importances_'):
        feature_importance = pd.DataFrame({
            'feature': predictor.feature_columns,
            'importance': predictor.best_model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\n" + "="*60)
        print("FEATURE IMPORTANCE")
        print("="*60)
        print(feature_importance.head(10))

if __name__ == "__main__":
    main()
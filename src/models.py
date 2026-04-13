"""
Machine learning models for bee classification
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import sys
sys.path.append('..')
from config import *

class BeeClassifier:
    """Train and evaluate multiple classifiers"""
    
    def __init__(self):
        self.models = {}
        self.results = {}
        
    def init_models(self):
        """Initialize all models"""
        self.models = {
            'Decision Tree': DecisionTreeClassifier(max_depth=10, random_state=RANDOM_STATE),
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
            'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=RANDOM_STATE),
            'SVM': SVC(kernel='rbf', probability=True, random_state=RANDOM_STATE)
        }
        print(f"✅ Initialized {len(self.models)} models")
        return self
    
    def train_all(self, X_train, y_train):
        """Train all models"""
        print("\n🚀 Training all models...")
        
        for name, model in self.models.items():
            print(f"  Training {name}...")
            model.fit(X_train, y_train)
        
        return self
    
    def evaluate_all(self, X_test, y_test):
        """Evaluate all models"""
        print("\n📊 Evaluating all models...")
        print("="*80)
        
        for name, model in self.models.items():
            y_pred = model.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            self.results[name] = {
                'accuracy': acc,
                'predictions': y_pred,
                'model': model
            }
            print(f"\n{name}:")
            print(f"  Accuracy: {acc:.4f}")
            print(f"  Classification Report:")
            print(classification_report(y_test, y_pred, target_names=CLASS_NAMES))
        
        return self
    
    def get_best_model(self):
        """Return the best model by accuracy"""
        best_name = max(self.results, key=lambda x: self.results[x]['accuracy'])
        return best_name, self.results[best_name]['model']
    
    def save_models(self, path=MODELS_PATH):
        """Save all trained models"""
        import os
        os.makedirs(path, exist_ok=True)
        
        for name, data in self.results.items():
            filename = f"{path}/{name.lower().replace(' ', '_')}.pkl"
            joblib.dump(data['model'], filename)
            print(f"✅ Saved: {filename}")
        
        return self
    
    def load_model(self, model_name, path=MODELS_PATH):
        """Load a specific model"""
        filename = f"{path}/{model_name.lower().replace(' ', '_')}.pkl"
        return joblib.load(filename)
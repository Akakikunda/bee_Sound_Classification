"""
Main training script for bee classification
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import os
import sys
sys.path.append('.')

from src.data_loader import DataLoader
from src.feature_extractor import FeatureExtractor
from src.models import BeeClassifier
from config import *

def main():
    print("="*80)
    print("🐝 BEE HIVE CLASSIFICATION PROJECT")
    print("="*80)
    
    # ========== STEP 1: Load Data ==========
    print("\n" + "="*80)
    print("STEP 1: LOADING DATA")
    print("="*80)
    
    loader = DataLoader()
    loader.find_files()
    loader.extract_segments()
    segments_by_class = loader.get_segments_by_class()
    balanced_segments = loader.balance_classes(segments_by_class)
    
    if len(balanced_segments) == 0:
        print("❌ No segments extracted! Please check your dataset.")
        return
    
    print(f"\n✅ Balanced dataset: {len(balanced_segments)} total segments")
    
    # ========== STEP 2: Extract Features ==========
    print("\n" + "="*80)
    print("STEP 2: EXTRACTING FEATURES")
    print("="*80)
    
    extractor = FeatureExtractor()
    
    # Extract features with error handling
    try:
        X_audio, X_spec, y = extractor.extract_all(balanced_segments)
        print(f"\n✅ Feature extraction complete:")
        print(f"   Audio features shape: {X_audio.shape}")
        print(f"   Spectrograms shape: {X_spec.shape}")
        print(f"   Labels shape: {y.shape}")
    except Exception as e:
        print(f"❌ Feature extraction failed: {e}")
        return
    
    # Check if we have enough samples
    if len(X_audio) < 10:
        print(f"❌ Not enough samples: {len(X_audio)}. Need at least 10.")
        return
    
    # ========== STEP 3: Split Data ==========
    print("\n" + "="*80)
    print("STEP 3: SPLITTING DATA")
    print("="*80)
    
    # Split into train+val (80%) and test (20%)
    try:
        X_audio_temp, X_audio_test, X_spec_temp, X_spec_test, y_temp, y_test = train_test_split(
            X_audio, X_spec, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
        )
        
        # Split train+val into train (80% of remaining) and val (20% of remaining)
        val_size = VAL_SIZE / (1 - TEST_SIZE)
        X_audio_train, X_audio_val, X_spec_train, X_spec_val, y_train, y_val = train_test_split(
            X_audio_temp, X_spec_temp, y_temp, test_size=val_size, stratify=y_temp, random_state=RANDOM_STATE
        )
        
        print(f"\n📊 Data splits:")
        print(f"   Training: {len(X_audio_train)} samples")
        print(f"   Validation: {len(X_audio_val)} samples")
        print(f"   Test: {len(X_audio_test)} samples")
    except Exception as e:
        print(f"❌ Data splitting failed: {e}")
        return
    
    # ========== STEP 4: Standardize Features ==========
    print("\n" + "="*80)
    print("STEP 4: STANDARDIZING FEATURES")
    print("="*80)
    
    scaler = StandardScaler()
    X_audio_train_scaled = scaler.fit_transform(X_audio_train)
    X_audio_val_scaled = scaler.transform(X_audio_val)
    X_audio_test_scaled = scaler.transform(X_audio_test)
    
    print("✅ Features standardized")
    
    # ADD THIS CODE RIGHT HERE ↓↓↓
    import joblib
    joblib.dump(scaler, 'models/scaler.pkl')
    print("✅ Scaler saved to models/scaler.pkl")
    # ADD THIS CODE RIGHT HERE ↑↑↑
    
    # ========== STEP 5: Apply PCA (Optional) ==========
    print("\n" + "="*80)
    print("STEP 5: APPLYING PCA")
    print("="*80)
    
    # Only apply PCA if we have enough features
    n_features = X_audio_train_scaled.shape[1]
    n_components = min(20, n_features - 1)
    
    if n_components > 1:
        pca = PCA(n_components=n_components)
        X_audio_train_pca = pca.fit_transform(X_audio_train_scaled)
        X_audio_val_pca = pca.transform(X_audio_val_scaled)
        X_audio_test_pca = pca.transform(X_audio_test_scaled)
        
        variance = pca.explained_variance_ratio_.sum()
        print(f"   PCA with {n_components} components: {variance:.2%} variance preserved")
        
        # Visualize PCA (only if we have at least 2 components)
        if n_components >= 2:
            plt.figure(figsize=(10, 8))
            colors = ['blue', 'red', 'green']
            for i, class_name in enumerate(CLASS_NAMES):
                class_indices = y_train == i
                if np.any(class_indices):
                    plt.scatter(X_audio_train_pca[class_indices, 0], 
                               X_audio_train_pca[class_indices, 1],
                               c=colors[i], label=class_name, alpha=0.6)
            plt.xlabel('PC1')
            plt.ylabel('PC2')
            plt.title('PCA Visualization of Bee Classes')
            plt.legend()
            
            # Create figures directory if it doesn't exist
            os.makedirs(FIGURES_PATH, exist_ok=True)
            plt.savefig(f"{FIGURES_PATH}/pca_visualization.png")
            plt.show()
    else:
        print(f"   Skipping PCA (only {n_features} features)")
        X_audio_train_pca = X_audio_train_scaled
        X_audio_val_pca = X_audio_val_scaled
        X_audio_test_pca = X_audio_test_scaled
    
    # ========== STEP 6: Train Models ==========
    print("\n" + "="*80)
    print("STEP 6: TRAINING MODELS")
    print("="*80)
    
    classifier = BeeClassifier()
    classifier.init_models()
    classifier.train_all(X_audio_train_scaled, y_train)
    classifier.evaluate_all(X_audio_test_scaled, y_test)
    
    # ========== STEP 7: Save Best Model ==========
    print("\n" + "="*80)
    print("STEP 7: SAVING MODELS")
    print("="*80)
    
    # Create models directory
    os.makedirs(MODELS_PATH, exist_ok=True)
    classifier.save_models()
    
    best_name, best_model = classifier.get_best_model()
    print(f"\n🏆 Best Model: {best_name}")
    print(f"   Accuracy: {classifier.results[best_name]['accuracy']:.4f}")
    
    # ========== STEP 8: Plot Confusion Matrix ==========
    print("\n" + "="*80)
    print("STEP 8: CONFUSION MATRIX")
    print("="*80)
    
    best_y_pred = classifier.results[best_name]['predictions']
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_test, best_y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title(f'Confusion Matrix - {best_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(f"{FIGURES_PATH}/confusion_matrix.png")
    plt.show()
    
    # ========== STEP 9: Save Results Summary ==========
    print("\n" + "="*80)
    print("STEP 9: SAVING RESULTS")
    print("="*80)
    
    os.makedirs(RESULTS_PATH, exist_ok=True)
    
    with open(f"{RESULTS_PATH}/results_summary.txt", 'w') as f:
        f.write("="*80 + "\n")
        f.write("BEE CLASSIFICATION RESULTS\n")
        f.write("="*80 + "\n\n")
        
        for name, result in classifier.results.items():
            f.write(f"{name}:\n")
            f.write(f"  Accuracy: {result['accuracy']:.4f}\n")
            f.write("\n")
        
        f.write(f"\n🏆 Best Model: {best_name}\n")
        f.write(f"   Accuracy: {classifier.results[best_name]['accuracy']:.4f}\n")
    
    print("✅ Results saved to results/results_summary.txt")
    
    print("\n" + "="*80)
    print("🎉 PROJECT COMPLETED SUCCESSFULLY!")
    print("="*80)

if __name__ == "__main__":
    main()
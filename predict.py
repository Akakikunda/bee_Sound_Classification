"""
Test the trained model on new audio files
"""

import os
import numpy as np
import librosa
import joblib
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import sys
sys.path.append('.')

from config import SAMPLE_RATE, DURATION, N_MFCC, CLASS_NAMES
from src.feature_extractor import FeatureExtractor

class BeePredictor:
    """Load trained model and predict on new audio files"""
    
    def __init__(self, model_path='models/k-nearest_neighbors.pkl'):
        # Load the trained model
        self.model = joblib.load(model_path)
        print(f"✅ Loaded model: {model_path}")
        
        # Load the scaler (same one used during training)
        self.scaler = joblib.load('models/scaler.pkl')
        
        # Initialize feature extractor
        self.extractor = FeatureExtractor()
        
        self.class_names = CLASS_NAMES
        
    def predict_from_file(self, audio_path):
        """
        Predict bee activity from an audio file
        
        Parameters:
        audio_path: path to your .wav or .mp3 file
        
        Returns:
        prediction: class name (Queen Present, Queen Absent, or Normal)
        confidence: how confident the model is
        probabilities: scores for all classes
        """
        
        # Check if file exists
        if not os.path.exists(audio_path):
            return {"error": f"File not found: {audio_path}"}
        
        print(f"\n🔊 Analyzing: {os.path.basename(audio_path)}")
        print("-" * 50)
        
        # Extract features from the audio
        try:
            # Load the audio file
            signal, sr = librosa.load(audio_path, sr=SAMPLE_RATE, duration=DURATION)
            
            # Ensure 10 seconds length
            target_samples = SAMPLE_RATE * DURATION
            if len(signal) < target_samples:
                signal = np.pad(signal, (0, target_samples - len(signal)))
            else:
                signal = signal[:target_samples]
            
            # Extract features (same as training)
            # MFCC features
            mfcc = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=N_MFCC)
            mfcc_mean = np.mean(mfcc, axis=1)
            mfcc_std = np.std(mfcc, axis=1)
            
            # Chroma features
            chroma = librosa.feature.chroma_stft(y=signal, sr=sr)
            chroma_mean = np.mean(chroma, axis=1)
            chroma_std = np.std(chroma, axis=1)
            
            # Spectral features
            spectral_centroids = librosa.feature.spectral_centroid(y=signal, sr=sr)[0]
            spectral_rolloff = librosa.feature.spectral_rolloff(y=signal, sr=sr)[0]
            
            # Combine all 52 features
            features = np.concatenate([
                mfcc_mean, mfcc_std,
                chroma_mean, chroma_std,
                [np.mean(spectral_centroids)],
                [np.mean(spectral_rolloff)]
            ])
            features = np.nan_to_num(features)
            
            # Scale features (using the same scaler from training)
            features_scaled = self.scaler.transform([features])
            
            # Get prediction
            prediction = self.model.predict(features_scaled)[0]
            prediction_class = self.class_names[prediction]
            
            # Get probabilities (confidence scores)
            if hasattr(self.model, 'predict_proba'):
                probabilities = self.model.predict_proba(features_scaled)[0]
                confidence = probabilities[prediction] * 100
                
                # Show all probabilities
                print("📊 Prediction Probabilities:")
                for i, name in enumerate(self.class_names):
                    bar = '█' * int(probabilities[i] * 50)
                    print(f"   {name:15} | {bar:50} {probabilities[i]*100:.1f}%")
            else:
                confidence = "N/A (model doesn't provide probabilities)"
                probabilities = None
            
            print("-" * 50)
            print(f"🎯 PREDICTION: {prediction_class}")
            if isinstance(confidence, float):
                print(f"   Confidence: {confidence:.1f}%")
            print("=" * 50)
            
            return {
                'audio_file': audio_path,
                'prediction': prediction_class,
                'confidence': confidence if isinstance(confidence, float) else None,
                'probabilities': probabilities,
                'class_index': prediction
            }
            
        except Exception as e:
            print(f"❌ Error processing audio: {e}")
            return {"error": str(e)}
    
    def predict_multiple(self, audio_folder, extensions=['.wav', '.mp3']):
        """
        Predict on all audio files in a folder
        
        Parameters:
        audio_folder: path to folder containing audio files
        extensions: list of file extensions to process
        """
        import glob
        
        # Find all audio files
        audio_files = []
        for ext in extensions:
            audio_files.extend(glob.glob(f"{audio_folder}/**/*{ext}", recursive=True))
        
        if not audio_files:
            print(f"❌ No audio files found in {audio_folder}")
            return []
        
        print(f"\n📁 Found {len(audio_files)} audio files")
        print("=" * 60)
        
        results = []
        for audio_file in audio_files:
            result = self.predict_from_file(audio_file)
            results.append(result)
        
        # Summary
        print("\n" + "=" * 60)
        print("📊 SUMMARY")
        print("=" * 60)
        
        from collections import Counter
        predictions = [r['prediction'] for r in results if 'prediction' in r]
        counts = Counter(predictions)
        
        for class_name in self.class_names:
            count = counts.get(class_name, 0)
            percentage = (count / len(predictions)) * 100 if predictions else 0
            print(f"   {class_name:15}: {count} files ({percentage:.1f}%)")
        
        return results


def main():
    """Main function to run predictions"""
    
    print("=" * 60)
    print("🐝 BEE HIVE ACTIVITY PREDICTOR")
    print("=" * 60)
    
    # Create predictor
    predictor = BeePredictor('models/k-nearest_neighbors.pkl')
    
    # ========== OPTION 1: Predict a single file ==========
    # Replace with your audio file path
    single_file = "path/to/your/audio.wav"  # CHANGE THIS!
    
    # Uncomment to test single file:
    # if os.path.exists(single_file):
    #     result = predictor.predict_from_file(single_file)
    # else:
    #     print(f"\n⚠️ Single file not found: {single_file}")
    #     print("   Either add the file or use Option 2 below")
    
    # ========== OPTION 2: Predict all files in a folder ==========
    # Replace with your folder path containing external audios
    external_audio_folder = "data/external_audios"  # CHANGE THIS!
    
    if os.path.exists(external_audio_folder):
        results = predictor.predict_multiple(external_audio_folder)
    else:
        print(f"\n⚠️ External audio folder not found: {external_audio_folder}")
        print("\n📁 Please create a folder and add your audio files:")
        print("   mkdir -p data/external_audios")
        print("   # Copy your .wav files into data/external_audios/")
        print("\n   OR run prediction on a single file by uncommenting Option 1")


if __name__ == "__main__":
    main()
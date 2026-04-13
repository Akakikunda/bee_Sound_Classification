"""
Feature extraction module for bee audio
"""

import numpy as np
import librosa
from scipy.ndimage import zoom
from tqdm import tqdm  # ADD THIS IMPORT
import sys
sys.path.append('..')
from config import *

class FeatureExtractor:
    """Extract features from audio segments"""
    
    def __init__(self, target_sr=SAMPLE_RATE, duration=DURATION):
        self.target_sr = target_sr
        self.duration = duration
        self.n_samples = target_sr * duration
        
    def extract_audio_features(self, audio_path, start=0, end=None):
        """Extract 52-dimensional audio features"""
        try:
            # Load audio segment
            if end is not None:
                signal, sr = librosa.load(audio_path, sr=self.target_sr, 
                                          offset=start, duration=min(end-start, self.duration))
            else:
                signal, sr = librosa.load(audio_path, sr=self.target_sr, duration=self.duration)
            
            # Ensure fixed length
            if len(signal) < self.n_samples:
                signal = np.pad(signal, (0, self.n_samples - len(signal)))
            else:
                signal = signal[:self.n_samples]
            
            # MFCC features (13 mean + 13 std = 26)
            mfcc = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=N_MFCC)
            mfcc_mean = np.mean(mfcc, axis=1)
            mfcc_std = np.std(mfcc, axis=1)
            
            # Chroma features (12 mean + 12 std = 24)
            chroma = librosa.feature.chroma_stft(y=signal, sr=sr)
            chroma_mean = np.mean(chroma, axis=1)
            chroma_std = np.std(chroma, axis=1)
            
            # Spectral features (2)
            spectral_centroids = librosa.feature.spectral_centroid(y=signal, sr=sr)[0]
            spectral_rolloff = librosa.feature.spectral_rolloff(y=signal, sr=sr)[0]
            
            # Combine all features (26 + 24 + 2 = 52)
            audio_features = np.concatenate([
                mfcc_mean, mfcc_std,
                chroma_mean, chroma_std,
                [np.mean(spectral_centroids)],
                [np.mean(spectral_rolloff)]
            ])
            audio_features = np.nan_to_num(audio_features)
            
            return audio_features.astype(np.float32)
            
        except Exception as e:
            print(f"Error: {e}")
            return np.zeros(FEATURE_DIM, dtype=np.float32)
    
    def extract_spectrogram(self, audio_path, start=0, end=None):
        """Extract spectrogram image (for CNN)"""
        try:
            if end is not None:
                signal, sr = librosa.load(audio_path, sr=self.target_sr,
                                          offset=start, duration=min(end-start, self.duration))
            else:
                signal, sr = librosa.load(audio_path, sr=self.target_sr, duration=self.duration)
            
            if len(signal) < self.n_samples:
                signal = np.pad(signal, (0, self.n_samples - len(signal)))
            else:
                signal = signal[:self.n_samples]
            
            # Create mel spectrogram
            S = librosa.feature.melspectrogram(y=signal, sr=sr, n_mels=128, fmax=8000)
            S_db = librosa.power_to_db(S, ref=np.max)
            
            # Resize to 224x224
            h, w = S_db.shape
            zoom_h = 224 / h
            zoom_w = 224 / w
            spec_resized = zoom(S_db, (zoom_h, zoom_w))
            
            # Convert to 3 channels
            spec_image = np.stack([spec_resized, spec_resized, spec_resized], axis=-1)
            
            # Normalize to [0, 1]
            spec_image = (spec_image - spec_image.min()) / (spec_image.max() - spec_image.min() + 1e-8)
            
            return spec_image.astype(np.float32)
            
        except Exception as e:
            return np.zeros((224, 224, 3), dtype=np.float32)
    
    def extract_all(self, segments):
        """Extract features for all segments"""
        print("\n🎵 Extracting features from segments...")
        
        X_audio = []
        X_spec = []
        y_labels = []
        
        # Use tqdm for progress bar
        for segment in tqdm(segments, desc="Extracting features"):
            audio_feat = self.extract_audio_features(
                segment['audio_file'],
                segment.get('start', 0),
                segment.get('end', None)
            )
            spec_img = self.extract_spectrogram(
                segment['audio_file'],
                segment.get('start', 0),
                segment.get('end', None)
            )
            
            X_audio.append(audio_feat)
            X_spec.append(spec_img)
            y_labels.append(CLASSES[segment['activity']])
        
        return np.array(X_audio), np.array(X_spec), np.array(y_labels)


# Test feature extractor
if __name__ == "__main__":
    from data_loader import DataLoader
    
    loader = DataLoader()
    loader.find_files()
    loader.extract_segments()
    segments_by_class = loader.get_segments_by_class()
    balanced_segments = loader.balance_classes(segments_by_class)
    
    extractor = FeatureExtractor()
    X_audio, X_spec, y = extractor.extract_all(balanced_segments[:100])  # Test with 100
    
    print(f"\n✅ Audio features shape: {X_audio.shape}")
    print(f"✅ Spectrogram shape: {X_spec.shape}")
    print(f"✅ Labels shape: {y.shape}")
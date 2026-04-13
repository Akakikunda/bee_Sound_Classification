"""
Data augmentation module for audio
"""

import numpy as np
import librosa
import sys
sys.path.append('..')
from config import *

class AudioAugmenter:
    """Apply data augmentation to audio signals"""
    
    def __init__(self, sr=SAMPLE_RATE):
        self.sr = sr
        
    def add_noise(self, signal, noise_level=AUGMENT_NOISE_LEVEL):
        """Add Gaussian noise"""
        noise = np.random.normal(0, noise_level, signal.shape)
        return signal + noise
    
    def time_stretch(self, signal, rate):
        """Stretch or compress time"""
        return librosa.effects.time_stretch(signal, rate=rate)
    
    def pitch_shift(self, signal, n_steps):
        """Shift pitch up or down"""
        return librosa.effects.pitch_shift(signal, sr=self.sr, n_steps=n_steps)
    
    def time_shift(self, signal, shift_seconds):
        """Shift audio forward/backward in time"""
        shift_samples = int(shift_seconds * self.sr)
        return np.roll(signal, shift_samples)
    
    def augment_signal(self, signal):
        """Apply all augmentations to create multiple versions"""
        augmented = [signal]  # Original
        
        # Add noise
        augmented.append(self.add_noise(signal))
        
        # Time stretch
        for rate in AUGMENT_TIME_STRETCH_RATES:
            augmented.append(self.time_stretch(signal, rate))
        
        # Pitch shift
        for steps in AUGMENT_PITCH_SHIFT_STEPS:
            augmented.append(self.pitch_shift(signal, steps))
        
        # Time shift
        for shift in AUGMENT_TIME_SHIFT_SECONDS:
            augmented.append(self.time_shift(signal, shift))
        
        return augmented
    
    def augment_dataset(self, X_audio, y_labels, target_samples_per_class=None):
        """Augment entire dataset to balance classes"""
        print("\n🔧 Augmenting dataset...")
        
        # Get unique classes
        unique_classes = np.unique(y_labels)
        
        if target_samples_per_class is None:
            # Target = max samples in any class
            class_counts = [np.sum(y_labels == c) for c in unique_classes]
            target_samples_per_class = max(class_counts)
        
        X_augmented = []
        y_augmented = []
        
        for class_label in unique_classes:
            # Get samples for this class
            class_indices = np.where(y_labels == class_label)[0]
            class_X = X_audio[class_indices]
            current_count = len(class_X)
            
            # Add all original samples
            for sample in class_X:
                X_augmented.append(sample)
                y_augmented.append(class_label)
            
            # If we need more samples, augment
            if current_count < target_samples_per_class:
                n_needed = target_samples_per_class - current_count
                
                # Randomly select samples to augment
                indices_to_augment = np.random.choice(len(class_X), n_needed, replace=True)
                
                for idx in indices_to_augment:
                    # Reconstruct signal from features (simplified - for demo)
                    # In practice, you'd augment before feature extraction
                    augmented_sample = class_X[idx] + np.random.normal(0, 0.1, class_X[idx].shape)
                    X_augmented.append(augmented_sample)
                    y_augmented.append(class_label)
        
        print(f"✅ Augmented from {len(X_audio)} to {len(X_augmented)} samples")
        
        return np.array(X_augmented), np.array(y_augmented)
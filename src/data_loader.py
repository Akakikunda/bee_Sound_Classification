"""
Data loading and preprocessing module
"""

import os
import glob
import numpy as np
import librosa
from tqdm import tqdm
import sys
sys.path.append('..')
from config import *

class DataLoader:
    """Load and organize bee audio data"""
    
    def __init__(self, raw_path=RAW_DATA_PATH):
        self.raw_path = raw_path
        self.audio_files = []
        self.lab_files = []
        self.segments = []
        
    def find_files(self):
        """Find all audio and annotation files"""
        self.audio_files = glob.glob(f"{self.raw_path}/**/*.wav", recursive=True)
        self.audio_files += glob.glob(f"{self.raw_path}/**/*.mp3", recursive=True)
        self.lab_files = glob.glob(f"{self.raw_path}/**/*.lab", recursive=True)
        
        print(f"Found {len(self.audio_files)} audio files")
        print(f"Found {len(self.lab_files)} annotation files")
        return self
    
    def parse_lab_file(self, lab_path):
        """Parse .lab file to extract segments"""
        segments = []
        try:
            with open(lab_path, 'r', encoding='utf-8', errors='ignore') as f:
                lines = f.readlines()
            
            for line in lines:
                line = line.strip()
                if not line or line == '.':
                    continue
                parts = line.split()
                if len(parts) >= 3:
                    try:
                        start = float(parts[0])
                        end = float(parts[1])
                        label = parts[2]
                        segments.append((start, end, label))
                    except:
                        continue
        except:
            pass
        return segments
    
    def classify_by_filename(self, filename):
        """Determine activity from filename"""
        f = filename.lower()
        if 'queenbee' in f and 'no_queenbee' not in f:
            return 'queen_present'
        elif 'no_queenbee' in f or 'missing queen' in f:
            return 'queen_absent'
        elif 'active' in f or 'calm' in f:
            return 'normal'
        else:
            return None
    
    def extract_segments(self, min_duration=5.0):
        """Extract bee segments from audio files"""
        print("\n📊 Extracting segments from audio files...")
        
        for audio_file in tqdm(self.audio_files, desc="Processing"):
            filename = os.path.basename(audio_file)
            
            # Find corresponding lab file
            lab_file = audio_file.replace('.wav', '.lab').replace('.mp3', '.lab')
            if not os.path.exists(lab_file):
                base_name = os.path.splitext(filename)[0]
                possible_lab = glob.glob(f"{self.raw_path}/**/{base_name}.lab", recursive=True)
                lab_file = possible_lab[0] if possible_lab else None
            
            if not lab_file or not os.path.exists(lab_file):
                continue
            
            activity = self.classify_by_filename(filename)
            if activity is None:
                continue
            
            segments = self.parse_lab_file(lab_file)
            
            for start, end, label in segments:
                if label == 'bee' and (end - start) >= min_duration:
                    self.segments.append({
                        'audio_file': audio_file,
                        'activity': activity,
                        'start': start,
                        'end': end,
                        'duration': end - start
                    })
        
        print(f"\n✅ Extracted {len(self.segments)} segments")
        return self
    
    def get_segments_by_class(self):
        """Get segments organized by class"""
        segments_by_class = {cls: [] for cls in CLASSES.keys()}
        for seg in self.segments:
            if seg['activity'] in segments_by_class:
                segments_by_class[seg['activity']].append(seg)
        
        print("\n📊 Class distribution:")
        for cls, segs in segments_by_class.items():
            print(f"  {cls}: {len(segs)} segments")
        
        return segments_by_class
    
    def balance_classes(self, segments_by_class):
        """Balance classes by undersampling"""
        # Find minimum class size
        min_samples = min(len(segs) for segs in segments_by_class.values())
        
        print(f"\n⚖️ Balancing classes to {min_samples} samples per class")
        
        balanced_segments = []
        for cls, segs in segments_by_class.items():
            # Randomly sample to match min_samples
            indices = np.random.choice(len(segs), min_samples, replace=False)
            for idx in indices:
                balanced_segments.append(segs[idx])
        
        return balanced_segments


# Test the data loader
if __name__ == "__main__":
    loader = DataLoader()
    loader.find_files()
    loader.extract_segments()
    segments_by_class = loader.get_segments_by_class()
    balanced = loader.balance_classes(segments_by_class)
    print(f"\n✅ Balanced dataset: {len(balanced)} total segments")
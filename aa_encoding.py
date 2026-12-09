# Reference program for Amino Acid encoding, not implemented in pipeline

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, classification_report

# Physicochemical dictionary for 21 Amino Acids
# Features: [Hydropathy, Charge_pH7, Volume_A3, Polarity_pKd, IsoelectricPoint_pI, Is_Aromatic, Is_Aliphatic]
AA_PROPERTIES = {
    'A': [ 1.8,   0,   88.6,  8.1,  6.00, 0, 1], # Alanine
    'R': [-4.5,  +1,  173.4, 10.5, 10.76, 0, 0], # Arginine
    'N': [-3.5,   0,  114.1, 11.6,  5.41, 0, 0], # Asparagine
    'D': [-3.5,  -1,  111.1, 13.0,  2.77, 0, 0], # Aspartic Acid
    'C': [ 2.5,   0,  108.5,  5.5,  5.07, 0, 0], # Cysteine
    'E': [-3.5,  -1,  138.4, 12.3,  3.22, 0, 0], # Glutamic Acid
    'Q': [-3.5,   0,  143.8, 10.5,  5.65, 0, 0], # Glutamine
    'G': [-0.4,   0,   60.1,  9.0,  5.97, 0, 0], # Glycine
    'H': [-3.2, +0.1, 153.2, 10.4,  7.59, 1, 0], # Histidine
    'I': [ 4.5,   0,  166.7,  5.2,  6.02, 0, 1], # Isoleucine
    'L': [ 3.8,   0,  166.7,  4.9,  5.98, 0, 1], # Leucine
    'K': [-3.9,  +1,  168.6, 11.3,  9.74, 0, 0], # Lysine
    'M': [ 1.9,   0,  162.9,  5.7,  5.74, 0, 0], # Methionine
    'F': [ 2.8,   0,  189.9,  5.2,  5.48, 1, 0], # Phenylalanine
    'P': [-1.6,   0,  112.7,  8.0,  6.30, 0, 0], # Proline
    'S': [-0.8,   0,   89.0,  9.2,  5.68, 0, 0], # Serine
    'T': [-0.7,   0,  116.1,  8.6,  5.60, 0, 0], # Threonine
    'W': [-0.9,   0,  227.8,  5.4,  5.89, 1, 0], # Tryptophan
    'Y': [-1.3,   0,  193.6,  6.2,  5.66, 1, 0], # Tyrosine
    'V': [ 4.2,   0,  140.0,  5.9,  5.96, 0, 1], # Valine
    'U': [ 2.5,   0,  122.0,  5.5,  5.47, 0, 0]  # Selenocysteine (Sec)
}

FEATURE_NAMES = ['hydropathy', 'charge', 'volume', 'polarity', 'pI', 'is_aromatic', 'is_aliphatic']

# Grantham Distance Matrix lookup (Simplified subset for illustration)
# Measures composite distance based on volume, structure, and polarity
GRANTHAM_DISTANCES = {
    ('A', 'R'): 112, ('A', 'D'): 126, ('A', 'E'): 107, ('R', 'E'): 54,
    ('K', 'E'): 56,  ('L', 'I'): 5,   ('U', 'C'): 18,  # Low distance for Sec to Cys
}

def get_grantham_distance(wt: str, mut: str) -> float:
    if wt == mut:
        return 0.0
    pair = (wt, mut)
    rev_pair = (mut, wt)
    return GRANTHAM_DISTANCES.get(pair, GRANTHAM_DISTANCES.get(rev_pair, 100.0))  # Default fallback 100

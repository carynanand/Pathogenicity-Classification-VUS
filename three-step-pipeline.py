
# ============================================================
# THREE-MODEL VARIANT PATHOGENICITY PIPELINE
#
# Model 1: Annotation-only
# Model 2: Physicochemical-only
# Model 3: Combined annotations + physicochemical features
#
# Includes:
# - VUS detection from clinvar_clnsig
# - Curated binary labels
# - Complete 20-amino-acid Grantham distance matrix
# - Stratified holdout evaluation
# - Retraining on all curated labeled records
# - Scoring of candidate VUS records
# - CSV outputs and saved model bundle
# ============================================================

import os
import re
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

from lightgbm import LGBMClassifier


# ============================================================
# STEP 1: LOAD DATA, CURATE LABELS, DETECT VUS
# ============================================================

CSV_PATH = "/content/drive/MyDrive/AASubs/mtDNA.csv"  # CHANGE THIS
OUTPUT_DIR = "/content/vus_model_outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(CSV_PATH, low_memory=False)

# Normalize column names.
df.columns = (
    df.columns.astype(str)
    .str.strip()
    .str.lstrip("#")
)

if "clinvar_clnsig" not in df.columns:
    raise KeyError(
        "clinvar_clnsig not found. Check your CSV column names."
    )

print("=" * 65)
print("DATASET")
print("=" * 65)
print("Dataset shape:", df.shape)


def normalize_clnsig(value):
    """Normalize separators and capitalization in clinical labels."""
    if pd.isna(value):
        return ""

    text = str(value).strip().lower()
    text = re.sub(r"[_-]+", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text


clnsig = df["clinvar_clnsig"].apply(normalize_clnsig)

# Explicit mapping: do not classify ambiguous labels automatically.
label_map = {
    "benign": 0,
    "likely benign": 0,
    "benign/likely benign": 0,
    "pathogenic": 1,
    "likely pathogenic": 1,
}

labels = clnsig.map(label_map)

# Keep only explicitly curated binary labels.
labeled_mask = labels.notna()

train_df = df.loc[labeled_mask].copy()
train_df["label"] = labels.loc[labeled_mask].astype(int)

# Detect explicit VUS / uncertain-significance labels.
vus_pattern = (
    r"\buncertain significance\b"
    r"|\bvariant of uncertain significance\b"
    r"|\bvariants of uncertain significance\b"
    r"|\bunknown significance\b"
    r"|\bVUS\b"
)

vus_mask = clnsig.str.contains(
    vus_pattern,
    case=False,
    regex=True,
    na=False,
)

vus_df = df.loc[vus_mask].copy()

# Exclude any candidate VUS that is also included in binary training.
# This should not occur with the explicit mappings above, but protects
# against accidental overlap if the label rules are later changed.
vus_df = vus_df.loc[~vus_df.index.isin(train_df.index)].copy()

print("\nClinical significance counts:")
print(
    df["clinvar_clnsig"]
    .fillna("<MISSING>")
    .value_counts()
    .to_string()
)

print("\nCurated labeled records:", len(train_df))
print("Benign records:", int((train_df["label"] == 0).sum()))
print("Pathogenic records:", int((train_df["label"] == 1).sum()))
print("Candidate VUS records:", len(vus_df))

print("\nExcluded clinical significance categories:")
print(
    df.loc[~labeled_mask, "clinvar_clnsig"]
    .fillna("<MISSING>")
    .value_counts()
    .head(20)
    .to_string()
)

if train_df.empty:
    raise ValueError("No curated labeled records were found.")

if train_df["label"].nunique() != 2:
    raise ValueError(
        "Training data must contain both benign and pathogenic labels."
    )

# Export detected VUS candidates for inspection.
vus_df.to_csv(
    os.path.join(OUTPUT_DIR, "candidate_vus_inspection.csv"),
    index=False,
)

# Save labeled records for reproducibility.
train_df.to_csv(
    os.path.join(OUTPUT_DIR, "curated_labeled_records.csv"),
    index=False,
)


# ============================================================
# STEP 2: GRANTHAM MATRIX AND FEATURE ENGINEERING
# ============================================================

# Grantham's three amino-acid properties:
# composition, polarity, molecular volume.
#
# The matrix below is calculated using the published formula.
# It may contain unrounded values that differ slightly from
# the rounded integer entries in the original publication.

GRANTHAM_PROPERTIES = {
    "A": (0.00, 8.1, 31.0),
    "R": (0.65, 10.5, 124.0),
    "N": (1.33, 11.6, 56.0),
    "D": (1.38, 13.0, 54.0),
    "C": (2.75, 5.5, 55.0),
    "Q": (0.89, 10.5, 85.0),
    "E": (0.92, 12.3, 83.0),
    "G": (0.74, 9.0, 3.0),
    "H": (0.58, 10.4, 96.0),
    "I": (0.00, 5.2, 111.0),
    "L": (0.00, 4.9, 111.0),
    "K": (0.33, 11.3, 119.0),
    "M": (0.00, 5.7, 105.0),
    "F": (0.00, 5.2, 132.0),
    "P": (0.39, 8.0, 32.5),
    "S": (1.42, 9.2, 32.0),
    "T": (0.71, 8.6, 61.0),
    "W": (0.13, 5.4, 170.0),
    "Y": (0.20, 6.2, 136.0),
    "V": (0.00, 5.9, 84.0),
}

ALPHA = 1.833
BETA = 0.1018
GAMMA = 0.000399
RHO = 50.723


def grantham_distance(aa1, aa2):
    """Calculate the Grantham distance between two standard amino acids."""
    if aa1 not in GRANTHAM_PROPERTIES:
        return np.nan

    if aa2 not in GRANTHAM_PROPERTIES:
        return np.nan

    c1, p1, v1 = GRANTHAM_PROPERTIES[aa1]
    c2, p2, v2 = GRANTHAM_PROPERTIES[aa2]

    distance = RHO * np.sqrt(
        ALPHA * (c1 - c2) ** 2
        + BETA * (p1 - p2) ** 2
        + GAMMA * (v1 - v2) ** 2
    )

    return float(distance)


amino_acids = list(GRANTHAM_PROPERTIES.keys())

grantham_matrix = pd.DataFrame(
    index=amino_acids,
    columns=amino_acids,
    dtype=float,
)

for aa1 in amino_acids:
    for aa2 in amino_acids:
        grantham_matrix.loc[aa1, aa2] = grantham_distance(
            aa1, aa2
        )

grantham_matrix.to_csv(
    os.path.join(OUTPUT_DIR, "grantham_distance_matrix.csv")
)

print("\nGrantham matrix saved.")
print("A to R distance:", grantham_distance("A", "R"))
print("L to I distance:", grantham_distance("L", "I"))
print("C to W distance:", grantham_distance("C", "W"))


# Standard three-letter to one-letter amino-acid mapping.
AA_THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D",
    "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G",
    "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
    "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "SEC": "U",
}


def normalize_aa(value):
    """
    Normalize a single amino-acid symbol or three-letter code.
    Nonstandard or unrecognized entries become missing.
    """
    if pd.isna(value):
        return np.nan

    value = str(value).strip().upper()

    if value in GRANTHAM_PROPERTIES or value == "U":
        return value

    if value in AA_THREE_TO_ONE:
        return AA_THREE_TO_ONE[value]

    return np.nan


# Physicochemical values used for derived features.
# Hydropathy values use the Kyte-Doolittle scale.
# Charge is a simplified approximate value at physiological pH.
# Volume and polarity use the Grantham property table.
#
# pI values are approximate standard amino-acid isoelectric points.
# Aromaticity and aliphatic indicators are binary descriptors.

AA_PROPERTIES = {
    "A": {"hydropathy": 1.8,  "charge": 0,    "pI": 6.00,
          "aromatic": 0, "aliphatic": 1},
    "R": {"hydropathy": -4.5, "charge": 1,   "pI": 10.76,
          "aromatic": 0, "aliphatic": 0},
    "N": {"hydropathy": -3.5, "charge": 0,   "pI": 5.41,
          "aromatic": 0, "aliphatic": 0},
    "D": {"hydropathy": -3.5, "charge": -1,  "pI": 2.77,
          "aromatic": 0, "aliphatic": 0},
    "C": {"hydropathy": 2.5,  "charge": 0,   "pI": 5.07,
          "aromatic": 0, "aliphatic": 0},
    "Q": {"hydropathy": -3.5, "charge": 0,   "pI": 5.65,
          "aromatic": 0, "aliphatic": 0},
    "E": {"hydropathy": -3.5, "charge": -1,  "pI": 3.22,
          "aromatic": 0, "aliphatic": 0},
    "G": {"hydropathy": -0.4, "charge": 0,   "pI": 5.97,
          "aromatic": 0, "aliphatic": 0},
    "H": {"hydropathy": -3.2, "charge": 0.1, "pI": 7.59,
          "aromatic": 1, "aliphatic": 0},
    "I": {"hydropathy": 4.5,  "charge": 0,   "pI": 6.02,
          "aromatic": 0, "aliphatic": 1},
    "L": {"hydropathy": 3.8,  "charge": 0,   "pI": 5.98,
          "aromatic": 0, "aliphatic": 1},
    "K": {"hydropathy": -3.9, "charge": 1,   "pI": 9.74,
          "aromatic": 0, "aliphatic": 0},
    "M": {"hydropathy": 1.9,  "charge": 0,   "pI": 5.74,
          "aromatic": 0, "aliphatic": 0},
    "F": {"hydropathy": 2.8,  "charge": 0,   "pI": 5.48,
          "aromatic": 1, "aliphatic": 0},
    "P": {"hydropathy": -1.6, "charge": 0,   "pI": 6.30,
          "aromatic": 0, "aliphatic": 0},
    "S": {"hydropathy": -0.8, "charge": 0,   "pI": 5.68,
          "aromatic": 0, "aliphatic": 0},
    "T": {"hydropathy": -0.7, "charge": 0,   "pI": 5.60,
          "aromatic": 0, "aliphatic": 0},
    "W": {"hydropathy": -0.9, "charge": 0,   "pI": 5.89,
          "aromatic": 1, "aliphatic": 0},
    "Y": {"hydropathy": -1.3, "charge": 0,   "pI": 5.66,
          "aromatic": 1, "aliphatic": 0},
    "V": {"hydropathy": 4.2,  "charge": 0,   "pI": 5.96,
          "aromatic": 0, "aliphatic": 1},
}


# Candidate annotation fields.
# Only fields present in the curated training DataFrame are used.
# Clinical significance, review status, identifiers and gene names
# are deliberately excluded as model predictors.
ANNOTATION_CANDIDATES = [
    "sift_score",
    "sift4g_score",
    "mutationtaster_score",
    "mutationassessor_score",
    "provean_score",
    "deogen2_score",
    "bayesdel_addaf_score",
    "bayesdel_noaf_score",
    "list_s2_score",
    "varity_r_score",
    "varity_er_score",
    "esm1b_score",
    "alphamissense_score",
    "gerp_rs",
    "phylop100way_vertebrate",
    "phylop470way_mammalian",
    "phylop17way_primate",
    "phastcons100way_vertebrate",
    "phastcons470way_mammalian",
    "phastcons17way_primate",
    "gnomad4.1_joint_af",
    "gnomad4.1_joint_sas_af",
    "alfa_south_asian_af",
]

annotation_columns = [
    col for col in ANNOTATION_CANDIDATES
    if col in train_df.columns
]

if not annotation_columns:
    raise ValueError(
        "No candidate annotation columns were found. "
        "Check your CSV column names."
    )

print("\nAnnotation features found:", len(annotation_columns))
print(annotation_columns)


def make_numeric_features(data, columns):
    """
    Convert selected annotation columns to numeric features.
    Missing values are retained for LightGBM to handle.
    """
    output = pd.DataFrame(index=data.index)

    for col in columns:
        if col in data.columns:
            output[col] = pd.to_numeric(
                data[col], errors="coerce"
            )

    return output


def make_aa_features(data):
    """
    Create physicochemical substitution features from aaref and aaalt.

    Features include:
    - Reference and alternate amino-acid properties
    - Signed and absolute property changes
    - Grantham distance

    The standard Grantham matrix contains the 20 conventional
    amino acids. Nonstandard residues such as U have missing
    Grantham distances.
    """
    required = {"aaref", "aaalt"}

    missing = required - set(data.columns)

    if missing:
        raise KeyError(
            "Missing amino-acid columns: "
            + ", ".join(sorted(missing))
        )

    ref = data["aaref"].apply(normalize_aa)
    alt = data["aaalt"].apply(normalize_aa)

    features = pd.DataFrame(index=data.index)

    features["grantham_distance"] = [
        grantham_distance(a, b)
        for a, b in zip(ref, alt)
    ]

    # Add properties for each amino acid and their changes.
    property_names = [
        "hydropathy",
        "charge",
        "pI",
        "aromatic",
        "aliphatic",
    ]

    for prop in property_names:
        ref_values = ref.map({
            aa: values[prop]
            for aa, values in AA_PROPERTIES.items()
        })

        alt_values = alt.map({
            aa: values[prop]
            for aa, values in AA_PROPERTIES.items()
        })

        features[f"ref_{prop}"] = ref_values
        features[f"alt_{prop}"] = alt_values
        features[f"delta_{prop}"] = alt_values - ref_values
        features[f"abs_delta_{prop}"] = (
            alt_values - ref_values
        ).abs()

    # Grantham composition, polarity and volume changes.
    for prop_index, prop_name in enumerate(
        ["composition", "polarity", "volume"]
    ):
        ref_values = ref.map({
            aa: values[prop_index]
            for aa, values in GRANTHAM_PROPERTIES.items()
        })

        alt_values = alt.map({
            aa: values[prop_index]
            for aa, values in GRANTHAM_PROPERTIES.items()
        })

        features[f"ref_{prop_name}"] = ref_values
        features[f"alt_{prop_name}"] = alt_values
        features[f"delta_{prop_name}"] = (
            alt_values - ref_values
        )
        features[f"abs_delta_{prop_name}"] = (
            alt_values - ref_values
        ).abs()

    return features


# Build feature matrices from the newly curated training records.
y = train_df["label"].astype(int)

X_annotation_all = make_numeric_features(
    train_df, annotation_columns
)

X_aa_all = make_aa_features(train_df)

# Drop columns that are entirely missing in training.
# Do not determine the feature schema from VUS data.
X_annotation_all = X_annotation_all.loc[
    :, X_annotation_all.notna().any(axis=0)
]

X_aa_all = X_aa_all.loc[
    :, X_aa_all.notna().any(axis=0)
]

if X_annotation_all.shape[1] == 0:
    raise ValueError("All annotation features are missing.")

if X_aa_all.shape[1] == 0:
    raise ValueError("All physicochemical features are missing.")

X_combined_all = pd.concat(
    [X_annotation_all, X_aa_all],
    axis=1,
)

# Protect against accidental duplicate feature names.
X_combined_all = X_combined_all.loc[
    :, ~X_combined_all.columns.duplicated()
]

print("\nFeature matrix dimensions:")
print("Annotation-only:", X_annotation_all.shape)
print("Physicochemical-only:", X_aa_all.shape)
print("Combined:", X_combined_all.shape)


# ============================================================
# STEP 3: EVALUATE, RETRAIN, AND SCORE CANDIDATE VUS
# ============================================================

# Use the same split for all three models.
# For a small dataset, results may vary substantially between splits.
train_indices, test_indices = train_test_split(
    train_df.index,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

y_train = y.loc[train_indices]
y_test = y.loc[test_indices]

feature_sets = {
    "Annotation-only": X_annotation_all,
    "Physicochemical-only": X_aa_all,
    "Combined": X_combined_all,
}

results = []
models = {}

for model_name, X in feature_sets.items():
    print("\n" + "=" * 65)
    print(model_name)
    print("=" * 65)




    # Evaluation model: fit only on the training split.
    evaluation_model = LGBMClassifier(
        objective="binary",
        n_estimators=200,
        learning_rate=0.03,
        num_leaves=15,
        class_weight="balanced",
        random_state=42,
        verbosity=-1,
    )

    evaluation_model.fit(
        X.loc[train_indices],
        y_train,
    )

    probabilities = evaluation_model.predict_proba(
        X.loc[test_indices]
    )[:, 1]

    # Threshold 0.5 is for comparison only, not a clinical cutoff.
    predictions = (probabilities >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    ).ravel()

    result = {
        "model": model_name,
        "n_test": len(y_test),
        "positive_test": int((y_test == 1).sum()),
        "roc_auc": roc_auc_score(y_test, probabilities),
        "average_precision": average_precision_score(
            y_test, probabilities
        ),
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "sensitivity": recall_score(
            y_test, predictions, zero_division=0
        ),
        "specificity": (
            tn / (tn + fp) if (tn + fp) else np.nan
        ),
        "f1": f1_score(
            y_test, predictions, zero_division=0
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }

    results.append(result)

    print(pd.DataFrame([result]).to_string(index=False))
    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Benign", "Pathogenic"],
            zero_division=0,
        )
    )

    # Refit a separate model on ALL curated labeled records
    # for the final VUS scoring stage.
    final_model = LGBMClassifier(
        objective="binary",
        n_estimators=200,
        learning_rate=0.03,
        num_leaves=15,
        class_weight="balanced",
        random_state=42,
        verbosity=-1,
    )

    final_model.fit(X, y)
    models[model_name] = final_model


# Save comparison results.
results_df = pd.DataFrame(results)

results_df.to_csv(
    os.path.join(OUTPUT_DIR, "three_model_comparison.csv"),
    index=False,
)

print("\n" + "=" * 65)
print("MODEL COMPARISON")
print("=" * 65)
print(results_df.to_string(index=False))


# ------------------------------------------------------------
# Build VUS features using exactly the same training schema.
# ------------------------------------------------------------

if len(vus_df) > 0:
    X_vus_annotation = make_numeric_features(
        vus_df, annotation_columns
    )

    X_vus_aa = make_aa_features(vus_df)

    # Reindex to training feature columns and their order.
    X_vus_annotation = X_vus_annotation.reindex(
        columns=X_annotation_all.columns
    )

    X_vus_aa = X_vus_aa.reindex(
        columns=X_aa_all.columns
    )

    X_vus_combined = pd.concat(
        [X_vus_annotation, X_vus_aa],
        axis=1,
    )

    X_vus_combined = X_vus_combined.reindex(
        columns=X_combined_all.columns
    )

    vus_feature_sets = {
        "Annotation-only": X_vus_annotation,
        "Physicochemical-only": X_vus_aa,
        "Combined": X_vus_combined,
    }

    vus_output = vus_df.copy()

    # Score every candidate VUS with all three final models.
    for model_name, X_vus in vus_feature_sets.items():
        model = models[model_name]

        score = model.predict_proba(X_vus)[:, 1]

        score_prefix = model_name.replace(" ", "_")

        vus_output[
            f"{score_prefix}_pathogenic_score"
        ] = score

        # Exploratory threshold prediction only.
        # This is not a clinically validated classification.
        vus_output[
            f"{score_prefix}_prediction_at_0.5"
        ] = (score >= 0.5).astype(int)

    vus_path = os.path.join(
        OUTPUT_DIR,
        "vus_three_model_scores.csv",
    )

    vus_output.to_csv(vus_path, index=False)

    print("\nCandidate VUS records scored:", len(vus_output))
    print("VUS score file:", vus_path)

    score_columns = [
        "Annotation-only_pathogenic_score",
        "Physicochemical-only_pathogenic_score",
        "Combined_pathogenic_score",
    ]

    print("\nExample VUS scores:")
    available_score_columns = [
        c for c in score_columns if c in vus_output.columns
    ]

    print(
        vus_output[available_score_columns].head(10).to_string()
    )

else:
    print(
        "\nNo VUS candidates were detected. "
        "No VUS score file was generated."
    )


# ------------------------------------------------------------
# Save the final models and feature schemas.
# ------------------------------------------------------------

bundle = {
    "models": models,
    "annotation_columns": list(X_annotation_all.columns),
    "physicochemical_columns": list(X_aa_all.columns),
    "combined_columns": list(X_combined_all.columns),
    "label_mapping": {
        "Benign": 0,
        "Likely benign": 0,
        "Pathogenic": 1,
        "Likely pathogenic": 1,
    },
    "grantham_properties": GRANTHAM_PROPERTIES,
    "grantham_matrix": grantham_matrix,
    "aa_properties": AA_PROPERTIES,
    "random_state": 42,
}

bundle_path = os.path.join(
    OUTPUT_DIR,
    "three_model_bundle.pkl",
)

joblib.dump(bundle, bundle_path)

print("\n" + "=" * 65)
print("PIPELINE FINISHED")
print("=" * 65)
print("Curated labeled records:", len(train_df))
print("Candidate VUS records:", len(vus_df))
print("Output directory:", OUTPUT_DIR)
print("Model bundle:", bundle_path)
print(
    "Files saved: grantham_distance_matrix.csv, "
    "curated_labeled_records.csv, candidate_vus_inspection.csv, "
    "three_model_comparison.csv, vus_three_model_scores.csv "
    "(if VUS were found), and three_model_bundle.pkl."
)

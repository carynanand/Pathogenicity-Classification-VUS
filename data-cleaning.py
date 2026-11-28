
import pandas as pd

# Use the same CSV file as your model
csv_path = "-------------"  # Replace with your actual file path
df = pd.read_csv(csv_path, low_memory=False)

# Clean column names
df.columns = (
    df.columns.astype(str)
    .str.strip()
    .str.lstrip("#")
)

print("Dataset shape:", df.shape)
print("\nColumns related to clinical significance:")
print([c for c in df.columns if "clinvar" in c.lower()
       or "signif" in c.lower()
       or "clinical" in c.lower()])

# Check the actual clinical significance values
column = "clinvar_clnsig"

if column in df.columns:
    print("\nMost common clinical significance values:")
    print(df[column].fillna("<MISSING>").astype(str)
          .value_counts(dropna=False).head(50).to_string())

    print("\nValues containing 'uncertain' or 'VUS':")
    values = df[column].fillna("").astype(str)
    mask = values.str.contains(
        r"uncertain|variant of unknown significance|\bVUS\b",
        case=False,
        regex=True,
        na=False
    )
    print(values[mask].value_counts().head(50).to_string())
else:
    print(f"\nColumn '{column}' not found. Check the column list above.")


# Normalize the clinical significance strings.
clnsig = (
    df["clinvar_clnsig"]
    .fillna("")
    .astype(str)
    .str.strip()
    .str.lower()
    .str.replace(r"[_-]+", " ", regex=True)
)

# Detect explicit VUS / uncertain significance entries.
vus_mask = clnsig.str.contains(
    r"\buncertain significance\b"
    r"|\bvariant of uncertain significance\b"
    r"|\bvariants of uncertain significance\b"
    r"|\bunknown significance\b"
    r"|\bVUS\b",
    case=False,
    regex=True,
    na=False
)

vus_df = df.loc[vus_mask].copy()

print("Candidate VUS records:", len(vus_df))
print("\nVUS label counts:")
print(vus_df["clinvar_clnsig"].value_counts())

vus_df.to_csv(
    "/content/candidate_vus_inspection.csv",
    index=False
)

print("\nSaved candidate VUS records.")

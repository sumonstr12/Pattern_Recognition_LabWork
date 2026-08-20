"""
Assignment-01
Name: Sumon Chandra Barman
Id : 220212
"""

# 1. Imports and Setup

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

pd.set_option('display.max_columns', 12)
plt.rcParams['figure.dpi'] = 110
np.random.seed(42)



# 2. Load Dataset

data = load_breast_cancer(as_frame=True)
df = data.frame.copy()
feature_names = list(data.feature_names)

X = df[feature_names].copy()
y = df['target'].copy()

class_names = {0: 'malignant', 1: 'benign'}
df['diagnosis'] = df['target'].map(class_names)

print(f"Shape of feature matrix : {X.shape}")
print(f"Number of features      : {len(feature_names)}")
print(f"Class distribution:\n{df['diagnosis'].value_counts()}")
print("\nFirst few rows of the dataset:")
print(df.head())
print("\n\n Load Breast Cancer Dataset Successfully! \n\n")



# 3. Basic Statistics per Class

# Mean by class
mean_by_class = df.groupby('diagnosis')[feature_names].mean().T
mean_by_class.columns = [f"mean_{c}" for c in mean_by_class.columns]
print("\nMean statistics by class (first 10 features):")
print(mean_by_class.round(3).head(10))

# Variance by class
var_by_class = df.groupby('diagnosis')[feature_names].var().T
var_by_class.columns = [f"var_{c}" for c in var_by_class.columns]
print("\nVariance statistics by class (first 10 features):")
print(var_by_class.round(3).head(10))

# Combined statistics
stats_summary = pd.concat([mean_by_class, var_by_class], axis=1)
print("\nCombined statistics (first 10 features):")
print(stats_summary.head(10))

# Correlation matrices per class
corr_malignant = df[df['diagnosis'] == 'malignant'][feature_names].corr()
corr_benign = df[df['diagnosis'] == 'benign'][feature_names].corr()

# Visualize correlation matrices
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
for ax, corr, title in zip(axes, [corr_malignant, corr_benign],
                            ['Malignant - Feature Correlation', 'Benign - Feature Correlation']):
    im = ax.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1)
    ax.set_title(title)
    ax.set_xticks(range(len(feature_names)))
    ax.set_yticks(range(len(feature_names)))
    ax.set_xticklabels(feature_names, rotation=90, fontsize=6)
    ax.set_yticklabels(feature_names, fontsize=6)
fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02, label='Pearson correlation')
plt.tight_layout()
plt.savefig('correlation_heatmaps.png', bbox_inches='tight')
plt.show()

# Display subset of correlation matrix
print("\nCorrelation matrix (malignant, first 6 features):")
print(corr_malignant[feature_names[:6]].round(2).head(6))



# 4. Normalization: Min-Max vs Z-score

# Min-Max normalization
minmax_scaler = MinMaxScaler()
X_minmax = pd.DataFrame(minmax_scaler.fit_transform(X), columns=feature_names)

# Z-score standardization
zscore_scaler = StandardScaler()
X_zscore = pd.DataFrame(zscore_scaler.fit_transform(X), columns=feature_names)

# Compare scaling statistics
scale_compare = pd.DataFrame({
    'raw_min':    X.min(),
    'raw_max':    X.max(),
    'raw_mean':   X.mean(),
    'raw_std':    X.std(),
    'minmax_min': X_minmax.min(),
    'minmax_max': X_minmax.max(),
    'zscore_mean': X_zscore.mean(),
    'zscore_std':  X_zscore.std(),
})
print("\nScaling comparison (first 10 features):")
print(scale_compare.round(3).head(10))

# Visual comparison of scaling methods
sample_feats = ['mean radius', 'mean area', 'mean smoothness', 'worst area']

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
X[sample_feats].boxplot(ax=axes[0])
axes[0].set_title('Raw features (original scale)')
axes[0].tick_params(axis='x', rotation=30)

X_minmax[sample_feats].boxplot(ax=axes[1])
axes[1].set_title('Min-Max normalized [0, 1]')
axes[1].tick_params(axis='x', rotation=30)

X_zscore[sample_feats].boxplot(ax=axes[2])
axes[2].set_title('Z-score standardized (mean 0, std 1)')
axes[2].tick_params(axis='x', rotation=30)

plt.tight_layout()
plt.savefig('normalization_comparison.png', bbox_inches='tight')
plt.show()



# 5. Dimensionality Reduction: PCA vs LDA

# Prepare standardized data
X_std = X_zscore.values

# --- PCA: 2 components ---
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_std)
print("\nPCA Results:")
print(f"Explained variance ratio (PCA, 2 comps): {pca.explained_variance_ratio_}")
print(f"Total variance captured: {pca.explained_variance_ratio_.sum():.3f}")

# --- LDA: max components = n_classes - 1 = 1 ---
lda = LinearDiscriminantAnalysis(n_components=1)
X_lda = lda.fit_transform(X_std, y)
print(f"LDA projection shape: {X_lda.shape}")

# Visualize PCA vs LDA projections
colors = {0: 'crimson', 1: 'steelblue'}
labels = {0: 'Malignant', 1: 'Benign'}

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for cls in [0, 1]:
    mask = (y == cls)
    axes[0].scatter(X_pca[mask, 0], X_pca[mask, 1], s=18, alpha=0.7,
                     c=colors[cls], label=labels[cls])
axes[0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)')
axes[0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)')
axes[0].set_title('PCA Projection (unsupervised, 2D)')
axes[0].legend()

for cls in [0, 1]:
    mask = (y == cls)
    axes[1].scatter(X_lda[mask, 0], X_pca[mask, 0], s=18, alpha=0.7,
                     c=colors[cls], label=labels[cls])
axes[1].set_xlabel('LD1 (supervised discriminant axis)')
axes[1].set_ylabel('PC1 (for visual spread only)')
axes[1].set_title('LDA Projection (LD1) vs PC1')
axes[1].legend()

plt.tight_layout()
plt.savefig('pca_vs_lda_2d.png', bbox_inches='tight')
plt.show()

# Pure 1D view of LDA separability
fig, ax = plt.subplots(figsize=(8, 5))
for cls in [0, 1]:
    mask = (y == cls)
    ax.hist(X_lda[mask, 0], bins=30, alpha=0.6, color=colors[cls],
            label=labels[cls], density=True)
ax.set_xlabel('LD1')
ax.set_ylabel('Density')
ax.set_title('LDA: 1D Class Separation (LD1 histogram)')
ax.legend()
plt.tight_layout()
plt.savefig('lda_1d_histogram.png', bbox_inches='tight')
plt.show()



# 6. Quantitative Separability Check

print("\n" + "="*60)
print("6. Quantitative Separability Check")
print("="*60)

# Logistic regression with cross-validation
acc_pca = cross_val_score(LogisticRegression(max_iter=1000), X_pca, y, cv=5).mean()
acc_lda = cross_val_score(LogisticRegression(max_iter=1000), X_lda, y, cv=5).mean()

print(f"5-fold CV accuracy using PCA(2D) features : {acc_pca:.4f}")
print(f"5-fold CV accuracy using LDA(1D) features  : {acc_lda:.4f}")


# 7. Save Processed Artifacts

# Save normalized features
X_minmax.to_csv('features_minmax.csv', index=False)
X_zscore.to_csv('features_zscore.csv', index=False)

# Save PCA and LDA projections with labels
pd.DataFrame(X_pca, columns=['PC1', 'PC2']).assign(
    diagnosis=df['diagnosis'].values
).to_csv('pca_2d.csv', index=False)

pd.DataFrame(X_lda, columns=['LD1']).assign(
    diagnosis=df['diagnosis'].values
).to_csv('lda_1d.csv', index=False)

print("\nAll files saved successfully to CSV files.")
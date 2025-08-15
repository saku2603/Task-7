import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.decomposition import PCA

# 1. Load dataset
df = pd.read_csv("breast-cancer.csv")

# 2. Drop 'id' column
df = df.drop(columns=['id'])

# 3. Encode target labels (M=1, B=0)
label_encoder = LabelEncoder()
df['diagnosis'] = label_encoder.fit_transform(df['diagnosis'])

# 4. Features & target
X = df.drop(columns=['diagnosis'])
y = df['diagnosis']

# 5. Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 6. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# 7. Train SVM with Linear kernel
svm_linear = SVC(kernel='linear', C=1)
svm_linear.fit(X_train, y_train)
linear_acc = svm_linear.score(X_test, y_test)

# 8. Train SVM with RBF kernel
svm_rbf = SVC(kernel='rbf', C=1, gamma='scale')
svm_rbf.fit(X_train, y_train)
rbf_acc = svm_rbf.score(X_test, y_test)

# 9. PCA for visualization
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Train on PCA data
svm_linear_vis = SVC(kernel='linear', C=1)
svm_linear_vis.fit(X_pca, y)

svm_rbf_vis = SVC(kernel='rbf', C=1, gamma='scale')
svm_rbf_vis.fit(X_pca, y)

# 10. Function to plot decision boundaries and save images
def plot_decision_boundary(model, X, y, title, filename):
    h = .02
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    plt.figure(figsize=(8, 6))
    plt.contourf(xx, yy, Z, alpha=0.3)
    plt.scatter(X[:, 0], X[:, 1], c=y, edgecolors='k', marker='o')
    plt.title(title)
    plt.savefig(filename, dpi=300, bbox_inches='tight')  # Save to file
    plt.show()

# 11. Plot decision boundaries and save in current folder
plot_decision_boundary(svm_linear_vis, X_pca, y, 
                       f"SVM Linear Kernel (Acc: {linear_acc:.2f})", 
                       "svm_linear_boundary.png")

plot_decision_boundary(svm_rbf_vis, X_pca, y, 
                       f"SVM RBF Kernel (Acc: {rbf_acc:.2f})", 
                       "svm_rbf_boundary.png")

# 12. Hyperparameter tuning for RBF kernel
param_grid = {'C': [0.1, 1, 10], 'gamma': ['scale', 0.1, 0.01]}
grid = GridSearchCV(SVC(kernel='rbf'), param_grid, cv=5)
grid.fit(X_train, y_train)

# 13. Best model results
best_params = grid.best_params_
best_score = grid.best_score_
cv_scores = cross_val_score(
    SVC(kernel='rbf', C=best_params['C'], gamma=best_params['gamma']), 
    X_scaled, y, cv=5
)

print("\n=== RESULTS ===")
print(f"Linear Kernel Accuracy: {linear_acc:.4f}")
print(f"RBF Kernel Accuracy: {rbf_acc:.4f}")
print(f"Best Params (RBF): {best_params}")
print(f"Best Cross-Validation Score: {best_score:.4f}")
print(f"Final CV Mean Score: {cv_scores.mean():.4f}")

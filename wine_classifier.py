# ===== Wine Classifier: an MLP on real table data =====
# Goal: look at the chemistry of a wine and predict which of 3 farms (vineyards) made it.

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Step 1: Load data
wine = load_wine()
X = wine.data            # the table: 178 wines (rows) x 13 measurements (columns)
y = wine.target          # the correct answer: farm 0, 1 or 2

print("Rows (wines):", X.shape[0])
print("Columns (measurements):", X.shape[1])

print("\nThe first wine (one row of the table):")
for name, value in zip(wine.feature_names, X[0]):
    print("  ", name, "=", round(value, 2))
print("   -> made by farm", y[0], "\n")

# Step 2: Split (hide 20% for the test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 3: Scale the columns so they are all on a similar size
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)   # learn the scaling from training data only
X_test = scaler.transform(X_test)         # use the same scaling on the test data

# Step 4: Create and train the neural network
model = MLPClassifier(hidden_layer_sizes=(16,), max_iter=1000, random_state=42)
model.fit(X_train, y_train)

# Step 5: Evaluate
print("Training accuracy:", round(model.score(X_train, y_train) * 100, 1), "%")
print("Test accuracy:", round(model.score(X_test, y_test) * 100, 1), "%")

# Step 6: Predict one wine from the test set
prediction = model.predict([X_test[0]])
print("Prediction for one test wine: farm", prediction[0], "| Real answer: farm", y_test[0])

# ---------- Pictures ----------

# Picture 1: Loss curve (how the loss went down during training)
plt.figure(figsize=(6, 4))
plt.plot(model.loss_curve_)
plt.title("Wine classifier: training loss (lower is better)")
plt.xlabel("epoch")
plt.ylabel("loss")
plt.tight_layout()
plt.savefig("wine_loss_curve.png")
plt.close()

# Picture 2: Two columns of the table, one dot per wine, colored by farm
alcohol = wine.data[:, 0]           # column 0 = alcohol
color = wine.data[:, 9]             # column 9 = color_intensity
plt.figure(figsize=(6, 4))
for farm in [0, 1, 2]:
    plt.scatter(alcohol[wine.target == farm], color[wine.target == farm], label="farm " + str(farm))
plt.title("Each dot is one wine (one row of the table)")
plt.xlabel("alcohol")
plt.ylabel("color intensity")
plt.legend()
plt.tight_layout()
plt.savefig("wine_scatter.png")
plt.close()

# Picture 3: Confusion matrix
ConfusionMatrixDisplay.from_estimator(model, X_test, y_test, cmap="Blues",
                                      display_labels=["farm 0", "farm 1", "farm 2"])
plt.title("Wine classifier: confusion matrix (test set)")
plt.tight_layout()
plt.savefig("wine_confusion_matrix.png")
plt.close()
print("Saved wine_confusion_matrix.png")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pygam import LogisticGAM, s
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split

# 1. Load Data
# Note: Ensure "disease_risk.csv" is in your working directory
df = pd.read_csv("disease_risk.csv")

X = df[["age", "bmi", "systolic_bp"]]
y = df["disease"]

# 2. Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Train Logistic GAM
# s(0), s(1), s(2) represent smooth terms for Age, BMI, and Systolic BP
gam = LogisticGAM(s(0) + s(1) + s(2)).fit(X_train, y_train)

# 4. Model Evaluation & Metrics
y_pred = gam.predict(X_test)
print(f"Model Accuracy: {accuracy_score(y_test, y_pred):.2f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# --- NEW: Confusion Matrix Visualizations ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Raw Counts
cm = confusion_matrix(y_test, y_pred)
disp1 = ConfusionMatrixDisplay(
    confusion_matrix=cm, display_labels=["No Disease", "Disease"]
)
disp1.plot(cmap=plt.cm.Blues, ax=ax1, values_format="d")
ax1.set_title("Confusion Matrix (Counts)")

# Normalized (Proportions)
disp2 = ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    display_labels=["No Disease", "Disease"],
    normalize="true",
    cmap=plt.cm.Greens,
    ax=ax2,
)
ax2.set_title("Confusion Matrix (Normalized %)")
plt.tight_layout()
plt.show()

# 5. Individual Patient Explanation
predicted_probs = gam.predict_proba(X_test)
disease_indices = np.where(y_pred == 1)[0]

if len(disease_indices) > 0:
    # Select the first patient predicted to have the disease
    sample_idx = disease_indices[0]
    sample_data = X_test.iloc[sample_idx]

    print("\n--- Selected Patient Data ---")
    print(sample_data)
    print(f"Predicted Probability of Disease: {predicted_probs[sample_idx]:.4f}")

    # Global Feature Influence Plots
    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    titles = ["Age", "BMI", "Systolic BP"]
    individual_contributions = []

    for i, ax in enumerate(axs):
        # Generate grid for smooth plotting
        XX = gam.generate_X_grid(term=i)
        pdep, confi = gam.partial_dependence(term=i, X=XX, width=0.95)

        # Calculate specific patient's contribution
        patient_val = sample_data.iloc[i]
        patient_row = np.zeros((1, 3))
        patient_row[0, i] = patient_val
        contribution = gam.partial_dependence(term=i, X=patient_row)[0]
        individual_contributions.append(contribution)

        # Plotting
        ax.plot(XX[:, i], pdep, label="Partial Dependence")
        ax.plot(XX[:, i], confi, c="r", ls="--", alpha=0.3)
        ax.axvline(
            patient_val, color="green", linestyle="--", label=f"Patient: {patient_val}"
        )
        ax.set_title(titles[i])
        ax.set_ylabel("Effect on Log-Odds")
        ax.legend()

    plt.suptitle("Global Feature Influence and Selected Patient Position")
    plt.tight_layout()
    plt.show()

    # Local Explanation Bar Chart
    plt.figure(figsize=(8, 4))
    colors = ["red" if c > 0 else "blue" for c in individual_contributions]
    plt.barh(titles, individual_contributions, color=colors)
    plt.axvline(0, color="black", linewidth=1)
    plt.title("Feature Contributions to this Patient's Risk")
    plt.xlabel("Contribution to Log-Odds (Positive = Increases Risk)")
    plt.show()

    # 6. Text Interpretation
    print("\n--- Interpretation of the Prediction ---")
    for i, title in enumerate(titles):
        impact = "increases" if individual_contributions[i] > 0 else "decreases"
        print(
            f"- The patient's {title} ({sample_data.iloc[i]}) {impact} the overall disease risk."
        )

    main_driver = titles[np.argmax(np.abs(individual_contributions))]
    print(
        f"\nSummary: The model predicted 'Disease' primarily because of the patient's {main_driver}, "
        "which had the strongest positive influence on the risk score."
    )
else:
    print("No positive disease cases found in the test set to explain.")
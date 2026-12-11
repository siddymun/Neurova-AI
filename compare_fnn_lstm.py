
import matplotlib.pyplot as plt
import pandas as pd

# Results from FNN and LSTM training
results = {
    "FNN": {
        "Accuracy": 81.13,
        "Precision": 85.00,
        "Recall": 81.00,
        "F1-score": 82.00
    },
    "LSTM": {
        "Accuracy": 73.58,
        "Precision": 75.00,
        "Recall": 74.00,
        "F1-score": 73.00
    }
}

# Create comparison table
df = pd.DataFrame(results).T

print("\nFNN VS LSTM MODEL COMPARISON")
print("============================")
print(df.round(2))

# Save comparison results
df.to_csv("fnn_lstm_comparison.csv")

# Create comparison chart
df.plot(kind="bar", figsize=(9, 5))

plt.title("FNN vs LSTM Performance Comparison")
plt.ylabel("Score (%)")
plt.xlabel("Model")
plt.ylim(0, 100)
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.tight_layout()

plt.savefig("fnn_lstm_comparison.png")
plt.show()

print("\nComparison table saved successfully!")
print("Comparison chart saved successfully!")

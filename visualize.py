import pandas as pd
import matplotlib.pyplot as plt

fake = pd.read_csv("Fake.csv")
real = pd.read_csv("True.csv")

fake["label"] = "Fake"
real["label"] = "Real"

data = pd.concat([fake, real])

# Chart 1: Fake vs Real count
plt.figure(figsize=(6, 4))
data["label"].value_counts().plot(kind="bar", color=["red", "green"])
plt.title("Number of Fake vs Real Articles")
plt.xlabel("Label")
plt.ylabel("Count")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("chart_label_distribution.png")
plt.show()

# Chart 2: Articles by subject
plt.figure(figsize=(8, 5))
data["subject"].value_counts().plot(kind="bar", color="steelblue")
plt.title("Articles by Subject")
plt.xlabel("Subject")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("chart_subject_distribution.png")
plt.show()

print("Charts saved as chart_label_distribution.png and chart_subject_distribution.png")
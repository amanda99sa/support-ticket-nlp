from datasets import load_dataset
import matplotlib.pyplot as plt

dataset = load_dataset("bitext/Bitext-customer-support-llm-chatbot-training-dataset", split="train")
df = dataset.to_pandas()

counts = df["category"].value_counts()


plt.bar(x=counts.index, height=counts.values)
plt.xlabel("Category")
plt.ylabel("No. of messages")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("category_dist.png")
plt.show()



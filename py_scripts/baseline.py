from datasets import load_dataset
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

dataset = load_dataset("bitext/Bitext-customer-support-llm-chatbot-training-dataset", split="train")
df = dataset.to_pandas()[["instruction", "category"]].copy()

#Clean data

df = df.dropna()
df["instruction"] = df["instruction"].str.strip() #strip strings of spaces at beginning and end
df = df[df["instruction"].ne("")] #filters out empty instructions after stripping

df = df.drop_duplicates(subset="instruction") #keep only one copy of same message 


#Preprocessing and splitting

train_val, test = train_test_split(df, test_size=0.2, random_state=42, stratify=df["category"]) #split whole dataset
train, val = train_test_split(train_val, test_size=0.25, random_state=42, stratify=train_val["category"]) #split train and val dataset into 20% val and 80% train

train.to_csv("train.csv", index=False)
val.to_csv("validation.csv", index=False)
test.to_csv("test.csv", index=False)

X_train = train["instruction"]
y_train = train["category"]
X_val = val["instruction"]
y_val = val["category"]

#Baseline

baseline_model = DummyClassifier(strategy="most_frequent") #simple model that predict most frequent category in training data
baseline_model.fit(X_train, y_train)

#Model 

text_model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(max_iter=2000, class_weight={"ACCOUNT": 0.8}))
text_model.fit(X_train, y_train)

most_pred = baseline_model.predict(X_val)
text_pred = text_model.predict(X_val)


#Metrics

baseline_f1 = f1_score(y_val, most_pred, average="macro")
model_f1 = f1_score(y_val, text_pred, average="macro")

report = classification_report(y_val, text_pred)

print("Baseline F1: ", baseline_f1, "Model F1: ", model_f1, report)


#Check which tickets the model got wrong

results = val[["instruction", "category"]].copy()
results["predicted_category"] = text_pred

mistakes = results[results["category"] != results["predicted_category"]]

print(f"{len(mistakes)} mistakes out of {len(results)} validation tickets")
print(mistakes.to_string(index=False))
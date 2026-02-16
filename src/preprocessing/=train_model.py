import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder

print("Loading CSV dataset...")

# Load CSV files
train_data = pd.read_csv("data/raw/KDDTrain+.csv")
test_data = pd.read_csv("data/raw/KDDTest+.csv")

print("Dataset Loaded Successfully!")
print("Training shape:", train_data.shape)

# Clean column names (remove quotes)
train_data.columns = train_data.columns.str.replace("'", "")
test_data.columns = test_data.columns.str.replace("'", "")

# Convert class to binary
train_data['class'] = train_data['class'].apply(lambda x: 0 if x == 'normal' else 1)
test_data['class'] = test_data['class'].apply(lambda x: 0 if x == 'normal' else 1)

# Encode categorical columns
categorical_cols = ["protocol_type", "service", "flag"]

encoder = LabelEncoder()

for col in categorical_cols:
    train_data[col] = encoder.fit_transform(train_data[col].astype(str))
    test_data[col] = encoder.transform(test_data[col].astype(str))

# Prepare features
X_train = train_data.drop(["class"], axis=1)
y_train = train_data["class"]

X_test = test_data.drop(["class"], axis=1)
y_test = test_data["class"]

print("Training Model...")

model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

print("Model Training Completed!")

# Evaluate
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

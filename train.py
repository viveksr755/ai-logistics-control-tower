import pandas as pd
from sqlalchemy import create_engine
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib
import warnings

# Suppress warnings for cleaner terminal output
warnings.filterwarnings('ignore')

# 1. Connect to PostgreSQL to get the "Gold" data
USERNAME = 'postgres'
PASSWORD = 'password' # <-- CHANGE THIS TO YOUR POSTGRES PASSWORD
HOST = 'localhost'
PORT = '5432'
DATABASE = 'logistics_db'
engine_url = f"postgresql://{USERNAME}:{PASSWORD}@{HOST}:{PORT}/{DATABASE}"

print("Fetching data from the 'gold_shipments' table...")
engine = create_engine(engine_url)
query = "SELECT * FROM gold_shipments"
df = pd.read_sql(query, engine)

# 2. Feature Engineering
print("Preprocessing data...")
# Convert timestamps to datetime objects
df['order_purchase_timestamp'] = pd.to_datetime(df['order_purchase_timestamp'])
df['order_estimated_delivery_date'] = pd.to_datetime(df['order_estimated_delivery_date'])

# Feature 1: Estimated transit time in days
df['est_transit_days'] = (df['order_estimated_delivery_date'] - df['order_purchase_timestamp']).dt.days

# Select the features we want to use for this baseline model
features = ['carrier_name', 'risk_flag', 'est_transit_days']
target = 'is_delayed'

# Filter out any rows with missing data in our feature set
df = df.dropna(subset=features + [target])

X = df[features]
y = df[target].astype(int) # Convert boolean True/False to 1/0 for XGBoost

# Convert categorical text data ('carrier_name') into numbers using One-Hot Encoding
X = pd.get_dummies(X, columns=['carrier_name'])

# MLE-2 Pro-Tip: Save the exact column names! 
# When our FastAPI receives new JSON data later, it must map perfectly to these columns.
model_columns = list(X.columns)

# 3. Train/Test Split
print("Splitting data for training and testing...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Train the XGBoost Model
print("Training XGBoost model...")
model = xgb.XGBClassifier(eval_metric='logloss', random_state=42)
model.fit(X_train, y_train)

# 5. Evaluate the Model
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print(f"\nModel Accuracy: {accuracy * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, predictions))

# 6. Save the model and the expected columns to a .pkl file
print("Saving model to disk...")
joblib.dump({'model': model, 'columns': model_columns}, 'eta_model.pkl')
print("Success! 'eta_model.pkl' created in your root directory.")
import streamlit as st
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="NYC Housing Prediction")

st.title("🏙️ NYC Housing Price Prediction (Decision Tree)")

# Load dataset
df = pd.read_csv("nyc_housing_base DecisionTree.csv")

st.subheader("📄 Dataset Preview")
st.dataframe(df.head())

# Show column names
st.subheader("🧾 Column Names")
st.write(list(df.columns))

# ---- TARGET COLUMN SELECTION (FIX) ----
target_column = st.selectbox(
    "Select Target Column (House Price)",
    df.columns
)

# Split X and y safely
X = df.drop(columns=[target_column])
y = df[target_column]

# Handle categorical columns automatically
X = pd.get_dummies(X, drop_first=True)

# Train model
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = DecisionTreeRegressor(random_state=42)
model.fit(X_train, y_train)

st.success("✅ Model trained successfully!")

# ---- USER INPUTS ----
st.subheader("🏠 Enter House Details")

input_data = {}

for col in X.columns:
    input_data[col] = st.number_input(f"{col}", value=0.0)

# Prediction
if st.button("🔮 Predict Price"):
    input_df = pd.DataFrame([input_data])
    prediction = model.predict(input_df)
    st.success(f"💰 Predicted Price: {prediction[0]:,.2f}")

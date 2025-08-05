import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
df = pd.read_csv("outputs/predicted_churn.csv")

# Add a simulated customer ID column (if you don't have one)
if 'customerID' not in df.columns:
    df.insert(0, 'customerID', ['CUST' + str(i).zfill(5) for i in range(1, len(df) + 1)])

st.title("📊 Churn Prediction Dashboard")

# Sidebar filters
st.sidebar.header("🔽 Filter Options")
gender_filter = st.sidebar.multiselect("Select Gender", df["gender"].unique(), default=df["gender"].unique())
contract_filter = st.sidebar.multiselect("Select Contract Type", df["Contract"].unique(), default=df["Contract"].unique())
internet_filter = st.sidebar.multiselect("Select Internet Service", df["InternetService"].unique(), default=df["InternetService"].unique())




# Filter data
filtered_df = df[
    (df["gender"].isin(gender_filter)) &
    (df["Contract"].isin(contract_filter)) &
    (df["InternetService"].isin(internet_filter))
]



# Show filtered data
st.subheader("📋 Filtered Churn Data")
st.dataframe(filtered_df)

# Pie chart for churned vs not churned
st.subheader("🥧 Churn vs Non-Churn")
fig1, ax1 = plt.subplots()
churn_counts = filtered_df['Predicted_Churn'].value_counts()
labels = ['No Churn', 'Churn']
ax1.pie(churn_counts, labels=labels, autopct='%1.1f%%', startangle=90)
ax1.axis('equal')
st.pyplot(fig1)

# Bar chart by Internet Service
st.subheader("📶 Churn Count by Internet Service")
fig2, ax2 = plt.subplots()
sns.countplot(data=filtered_df, x='InternetService', hue='Predicted_Churn', ax=ax2)
ax2.set_ylabel("Customer Count")
ax2.set_title("Churn by Internet Service")
st.pyplot(fig2)

# Bar chart by Contract
st.subheader("📜 Churn Count by Contract Type")
fig3, ax3 = plt.subplots()
sns.countplot(data=filtered_df, x='Contract', hue='Predicted_Churn', ax=ax3)
ax3.set_ylabel("Customer Count")
ax3.set_title("Churn by Contract Type")
st.pyplot(fig3)

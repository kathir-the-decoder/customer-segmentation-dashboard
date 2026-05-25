
import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    page_icon="🧑‍💼",
    layout="wide"
)

st.markdown("""
    <style>
    /* Multiselect tag background and text */
    span[data-baseweb="tag"] {
        background-color: #1f77b4 !important;
        color: white !important;
        border-radius: 6px !important;
    }
    /* Remove button inside tag */
    span[data-baseweb="tag"] span[role="presentation"] {
        color: white !important;
    }
    </style>
""", unsafe_allow_html=True)

# Load Data
df = pd.read_csv("customer_data.csv")

st.title("🧑‍💼 Customer Segmentation Dashboard")
st.markdown("Analyze customer behavior and identify customer segments using clustering.")

# Sidebar Filters
st.sidebar.header("📌 Filters")

city_filter = st.sidebar.multiselect(
    "Select City",
    options=df["City"].unique(),
    default=df["City"].unique()
)

gender_filter = st.sidebar.multiselect(
    "Select Gender",
    options=df["Gender"].unique(),
    default=df["Gender"].unique()
)

filtered_df = df[
    (df["City"].isin(city_filter)) &
    (df["Gender"].isin(gender_filter))
]

# KPIs
total_customers = filtered_df["Customer_ID"].count()
avg_income = int(filtered_df["Annual_Income"].mean())
avg_spending = int(filtered_df["Spending_Score"].mean())

col1, col2, col3 = st.columns(3)

col1.metric("👥 Total Customers", total_customers)
col2.metric("💰 Avg Income", f"₹{avg_income:,}")
col3.metric("🛍 Avg Spending Score", avg_spending)

st.divider()

# Clustering
features = filtered_df[[
    "Annual_Income",
    "Spending_Score",
    "Purchase_Frequency",
    "Avg_Order_Value"
]]

scaler = StandardScaler()
scaled_features = scaler.fit_transform(features)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
filtered_df["Cluster"] = kmeans.fit_predict(scaled_features)

cluster_names = {
    0: "Budget Customers",
    1: "Regular Customers",
    2: "High Value Customers"
}

filtered_df["Segment"] = filtered_df["Cluster"].map(cluster_names)

# Scatter Plot
st.subheader("📊 Customer Segmentation")

fig1 = px.scatter(
    filtered_df,
    x="Annual_Income",
    y="Spending_Score",
    color="Segment",
    size="Avg_Order_Value",
    hover_data=["Customer_ID", "City"],
    title="Income vs Spending Score"
)

st.plotly_chart(fig1, use_container_width=True)

# Segment Distribution
st.subheader("📌 Segment Distribution")

segment_count = filtered_df["Segment"].value_counts().reset_index()
segment_count.columns = ["Segment", "Count"]

fig2 = px.pie(
    segment_count,
    names="Segment",
    values="Count",
    title="Customer Segment Distribution"
)

st.plotly_chart(fig2, use_container_width=True)

# City-wise Analysis
st.subheader("🌍 City-wise Customer Analysis")

city_analysis = filtered_df.groupby("City")["Annual_Income"].mean().reset_index()

fig3 = px.bar(
    city_analysis,
    x="City",
    y="Annual_Income",
    color="City",
    title="Average Income by City",
    text_auto=True
)

st.plotly_chart(fig3, use_container_width=True)

# Customer Table
st.subheader("📄 Customer Data")

st.dataframe(filtered_df, use_container_width=True)

st.markdown("---")
st.markdown("Developed using Python, Streamlit, Scikit-learn, Pandas, and Plotly.")

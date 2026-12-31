from pathlib import Path
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Titanic EDA Dashboard", page_icon="📊", layout="wide")

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "dataset.csv"

st.title("Titanic Dataset - Exploratory Data Analysis (EDA)")
st.markdown(
    "Is interactive dashboard mein data overview, cleaning, missing values analysis, "
    "aur survival patterns ki visualizations shamil hain."
)

if not DATA_PATH.exists():
    st.error("dataset.csv file nahi mili! Check karein ke dataset.csv usi folder mein hai jahan app.py hai.")
    st.stop()


@st.cache_data
def load_data(path_str: str) -> pd.DataFrame:
    return pd.read_csv(path_str)


raw_df = load_data(str(DATA_PATH))

# --- Data Cleaning Pipeline ---
df_clean = raw_df.copy()
missing_before = raw_df.isnull().sum()
duplicates_count = int(raw_df.duplicated().sum())

if "deck" in df_clean.columns:
    df_clean = df_clean.drop(columns=["deck"])
if "age" in df_clean.columns:
    df_clean["age"] = df_clean["age"].fillna(df_clean["age"].median())
if "embarked" in df_clean.columns and not df_clean["embarked"].dropna().empty:
    df_clean["embarked"] = df_clean["embarked"].fillna(df_clean["embarked"].mode()[0])
if "embark_town" in df_clean.columns and not df_clean["embark_town"].dropna().empty:
    df_clean["embark_town"] = df_clean["embark_town"].fillna(df_clean["embark_town"].mode()[0])

df_clean = df_clean.drop_duplicates().reset_index(drop=True)

# --- Sidebar Filters ---
st.sidebar.header("Filters")

class_opts = sorted(df_clean["class"].dropna().unique().tolist())
sex_opts = sorted(df_clean["sex"].dropna().unique().tolist())
town_opts = sorted(df_clean["embark_town"].dropna().unique().tolist())

selected_class = st.sidebar.multiselect("Passenger Class", class_opts, default=class_opts)
selected_sex = st.sidebar.multiselect("Gender", sex_opts, default=sex_opts)
selected_town = st.sidebar.multiselect("Embark Town", town_opts, default=town_opts)

filtered_df = df_clean[
    df_clean["class"].isin(selected_class)
    & df_clean["sex"].isin(selected_sex)
    & df_clean["embark_town"].isin(selected_town)
]

if filtered_df.empty:
    st.warning("Selected filters ke mutabiq koi record nahi mila. Sidebar se kam az kam ek option select karein.")
    st.stop()

# --- KPI Summary ---
k1, k2, k3, k4 = st.columns(4)
k1.metric("Passengers (Filtered)", f"{len(filtered_df)}")
k2.metric("Survival Rate", f"{filtered_df['survived'].mean() * 100:.1f}%")
k3.metric("Average Age", f"{filtered_df['age'].mean():.1f} yrs")
k4.metric("Average Fare", f"${filtered_df['fare'].mean():.2f}")

# --- Tabs ---
tab1, tab2, tab3, tab4 = st.tabs([
    "1. Data Overview",
    "2. Data Cleaning",
    "3. Visualizations",
    "4. Explorer & Insights",
])

with tab1:
    st.subheader("Raw Dataset Preview")
    st.dataframe(raw_df.head(15))

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Column Data Types")
        dtype_df = pd.DataFrame({
            "Column": raw_df.columns,
            "Data Type": raw_df.dtypes.astype(str).values,
        })
        st.dataframe(dtype_df)
    with c2:
        st.subheader("Statistical Summary (Numeric)")
        st.dataframe(raw_df.select_dtypes(include="number").describe().round(2))

with tab2:
    st.subheader("Cleaning Summary: Before vs After")
    m1, m2, m3 = st.columns(3)
    m1.metric("Original Shape", f"{raw_df.shape[0]} rows, {raw_df.shape[1]} cols")
    m2.metric("Duplicates Removed", f"{duplicates_count}")
    m3.metric("Cleaned Shape", f"{df_clean.shape[0]} rows, {df_clean.shape[1]} cols")

    st.markdown(
        """
        **Cleaning Steps Applied:**
        1. `deck` column drop kiya gaya kyunki uss mein sab se zyada missing values thin.
        2. `age` ki missing values median se fill ki gayin (outliers se bachne ke liye).
        3. `embarked` aur `embark_town` ki missing values mode (most frequent value) se fill ki gayin.
        4. Duplicate rows remove ki gayin.
        """
    )

    st.subheader("Missing Values Before Cleaning")
    missing_df = pd.DataFrame({
        "Column": missing_before.index,
        "Missing Count": missing_before.values,
        "Missing %": (missing_before.values / len(raw_df) * 100).round(2),
    })
    st.dataframe(missing_df)

    missing_nonzero = missing_before[missing_before > 0]
    if not missing_nonzero.empty:
        fig, ax = plt.subplots(figsize=(7, 3.5))
        missing_nonzero.plot(kind="bar", ax=ax, color="#e34a33")
        ax.set_ylabel("Missing Values Count")
        ax.set_title("Columns With Missing Values (Before Cleaning)")
        plt.xticks(rotation=30)
        st.pyplot(fig)
        plt.close(fig)

    st.success(f"Remaining missing values after cleaning: {int(df_clean.isnull().sum().sum())}")

with tab3:
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Survival Rate by Gender")
        fig1, ax1 = plt.subplots(figsize=(5.5, 3.8))
        sns.barplot(data=filtered_df, x="sex", y="survived", color="#2b8cbe", errorbar=None, ax=ax1)
        ax1.set_ylim(0, 1)
        ax1.set_ylabel("Survival Rate")
        ax1.set_xlabel("Gender")
        st.pyplot(fig1)
        plt.close(fig1)

    with col_b:
        st.subheader("Survival Rate by Class")
        fig2, ax2 = plt.subplots(figsize=(5.5, 3.8))
        class_order = [c for c in ["First", "Second", "Third"] if c in filtered_df["class"].values]
        sns.barplot(
            data=filtered_df,
            x="class",
            y="survived",
            order=class_order,
            color="#31a354",
            errorbar=None,
            ax=ax2,
        )
        ax2.set_ylim(0, 1)
        ax2.set_ylabel("Survival Rate")
        ax2.set_xlabel("Passenger Class")
        st.pyplot(fig2)
        plt.close(fig2)

    col_c, col_d = st.columns(2)

    with col_c:
        st.subheader("Age Distribution")
        fig3, ax3 = plt.subplots(figsize=(5.5, 3.8))
        age_series = filtered_df["age"].dropna()
        use_kde = len(age_series) > 1 and age_series.nunique() > 1
        sns.histplot(age_series, bins=25, kde=use_kde, color="#2c7fb8", ax=ax3)
        ax3.set_xlabel("Age")
        ax3.set_ylabel("Count")
        st.pyplot(fig3)
        plt.close(fig3)

    with col_d:
        st.subheader("Fare Distribution by Class")
        fig4, ax4 = plt.subplots(figsize=(5.5, 3.8))
        class_order = [c for c in ["First", "Second", "Third"] if c in filtered_df["class"].values]
        sns.boxplot(data=filtered_df, x="class", y="fare", order=class_order, color="#41b6c4", ax=ax4)
        ax4.set_xlabel("Passenger Class")
        ax4.set_ylabel("Fare")
        st.pyplot(fig4)
        plt.close(fig4)

    st.subheader("Correlation Heatmap (Numeric Columns)")
    numeric_df = filtered_df.select_dtypes(include="number")
    if numeric_df.shape[1] > 1 and len(filtered_df) > 1:
        corr = numeric_df.corr()
        fig5, ax5 = plt.subplots(figsize=(7.5, 4.5))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5, ax=ax5)
        ax5.set_title("Feature Correlation Matrix")
        st.pyplot(fig5)
        plt.close(fig5)
    else:
        st.info("Heatmap ke liye kam az kam 2 numeric rows aur columns chahiye.")

with tab4:
    st.subheader("Custom Distribution Explorer")
    num_cols = filtered_df.select_dtypes(include="number").columns.tolist()
    chosen_col = st.selectbox("Kisi bhi numeric column ko analyze karein:", num_cols)
    col_data = filtered_df[chosen_col].dropna()
    fig6, ax6 = plt.subplots(figsize=(7, 3.5))
    sns.histplot(col_data, kde=(len(col_data) > 1 and col_data.nunique() > 1), color="#756bb1", ax=ax6)
    ax6.set_title(f"Distribution of {chosen_col}")
    st.pyplot(fig6)
    plt.close(fig6)

    st.subheader("Key Insights (Current Filters)")
    st.write(f"- **Overall Survival Rate:** {filtered_df['survived'].mean() * 100:.1f}%")
    sex_rates = filtered_df.groupby("sex", observed=True)["survived"].mean() * 100
    for s_name, s_rate in sex_rates.items():
        st.write(f"- **Survival Rate ({str(s_name).title()}):** {s_rate:.1f}%")
    class_rates = filtered_df.groupby("class", observed=True)["survived"].mean() * 100
    for c_name, c_rate in class_rates.items():
        st.write(f"- **Survival Rate ({c_name} Class):** {c_rate:.1f}%")
    st.write(f"- **Median Age:** {filtered_df['age'].median():.1f} years | **Median Fare:** ${filtered_df['fare'].median():.2f}")

    st.subheader("Filtered Dataset")
    st.dataframe(filtered_df.head(50))
    csv_data = filtered_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Cleaned Filtered CSV",
        data=csv_data,
        file_name="titanic_cleaned_filtered.csv",
        mime="text/csv",
    )

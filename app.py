import os
import io
import requests
import streamlit as st
import pandas as pd
import plotly.express as px
from dotenv import load_dotenv

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Data Analyst Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

load_dotenv()

NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")

if not NVIDIA_API_KEY:
    try:
        NVIDIA_API_KEY = st.secrets["NVIDIA_API_KEY"]
    except Exception:
        NVIDIA_API_KEY = None

NVIDIA_API_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
NVIDIA_MODEL = "nvidia/nemotron-3.5-bolt-e4b"


# --------------------------------------------------
# 2. PREMIUM MIDNIGHT + BLUE + VIOLET + CYAN THEME
# --------------------------------------------------

st.markdown("""
<style>
:root {
    --navy: #0B1020;
    --panel: #151D33;
    --blue: #536DFF;
    --violet: #9B6BFF;
    --cyan: #35D6E8;
}
.stApp {
    background:
        radial-gradient(ellipse at 8% 0%, rgba(83,109,255,.18), transparent 35%),
        radial-gradient(ellipse at 92% 12%, rgba(155,107,255,.14), transparent 32%),
        linear-gradient(135deg, #0B1020 0%, #111A30 55%, #101629 100%);
    color: #F4F7FF;
}
[data-testid="stHeader"] { background: rgba(11,16,32,.82); }
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #111A30 0%, #171D38 100%);
    border-right: 1px solid rgba(126,145,210,.20);
}
[data-testid="stSidebar"] * { color: #E8EDFF; }
h1, h2, h3, h4 {
    color: #F7F8FF !important;
    letter-spacing: -0.025em;
    font-weight: 700 !important;
}
p, label, .stCaption, [data-testid="stMarkdownContainer"] { color: #D0D8ED; }
[data-testid="stMetric"] {
    background: linear-gradient(145deg, rgba(30,43,73,.96), rgba(26,32,61,.96));
    border: 1px solid rgba(122,145,220,.25);
    border-radius: 18px;
    padding: 19px 20px;
    box-shadow: 0 12px 30px rgba(0,0,0,.16);
}
[data-testid="stMetricLabel"] { color: #AAB6D3 !important; }
[data-testid="stMetricValue"] { color: #8EA2FF !important; font-weight: 750; }
[data-testid="stMetricDelta"] { color: #55D6C2 !important; }
.stButton > button, .stDownloadButton > button {
    background: linear-gradient(105deg, #536DFF 0%, #805BEE 58%, #9B6BFF 100%);
    color: #FFFFFF !important;
    border: 1px solid rgba(190,197,255,.22);
    border-radius: 11px;
    padding: 10px 19px;
    font-weight: 650;
    transition: all .2s ease;
    box-shadow: 0 7px 18px rgba(83,109,255,.20);
}
.stButton > button:hover, .stDownloadButton > button:hover {
    border-color: #55D6E8;
    box-shadow: 0 9px 24px rgba(53,214,232,.18);
    transform: translateY(-1px);
}
[data-testid="stFileUploader"] {
    background: rgba(25,37,64,.72);
    border: 1px dashed rgba(83,109,255,.65);
    border-radius: 15px;
    padding: 14px;
}
[data-testid="stDataFrame"], [data-testid="stTable"] {
    border: 1px solid rgba(122,145,220,.25);
    border-radius: 12px;
    overflow: hidden;
}
[data-baseweb="select"] > div, [data-baseweb="input"] > div,
[data-baseweb="textarea"] > div {
    background: #18233D;
    border-color: rgba(122,145,220,.35);
    border-radius: 10px;
}
[data-testid="stChatMessage"] {
    background: rgba(29,41,68,.72);
    border: 1px solid rgba(122,145,220,.18);
    border-radius: 14px;
}
hr { border-color: rgba(122,145,220,.24); }
.hero {
    position: relative;
    overflow: hidden;
    background:
        radial-gradient(circle at 90% 10%, rgba(53,214,232,.22), transparent 28%),
        linear-gradient(115deg, #202E59 0%, #29275B 52%, #3B286A 100%);
    padding: 38px 40px;
    border-radius: 23px;
    border: 1px solid rgba(160,174,255,.30);
    margin: 8px 0 28px 0;
    box-shadow: 0 18px 45px rgba(0,0,0,.22);
}
.hero h1 { font-size: clamp(28px, 3vw, 42px); margin-bottom: 10px; }
.hero p { color: #D8E2FF; font-size: 16px; max-width: 850px; line-height: 1.7; }
.section-card {
    background: linear-gradient(145deg, #192642, #1C2341);
    border: 1px solid rgba(122,145,220,.23);
    padding: 22px;
    border-radius: 17px;
    margin-bottom: 16px;
}
.footer {
    background:
        radial-gradient(circle at 15% 0%, rgba(83,109,255,.14), transparent 35%),
        linear-gradient(135deg, #121B31, #1B2040);
    border: 1px solid rgba(122,145,220,.25);
    padding: 30px 22px;
    border-radius: 18px;
    text-align: center;
    margin-top: 55px;
}
.footer h3 { margin-bottom: 8px; }
.footer p { color: #AAB6D3; margin: 7px 0; }
.footer .social-links {
    display: flex;
    justify-content: center;
    flex-wrap: wrap;
    gap: 12px;
    margin: 18px 0;
}
.footer a {
    color: #70DCEC !important;
    text-decoration: none !important;
    font-weight: 600;
    padding: 9px 15px;
    border: 1px solid rgba(112,220,236,.28);
    border-radius: 999px;
    background: rgba(53,214,232,.07);
    display: inline-block;
    transition: all .2s ease;
}
.footer a:hover {
    color: #FFFFFF !important;
    background: linear-gradient(100deg, #536DFF, #805BEE);
    border-color: transparent;
}
[data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"] {
    gap: 1rem;
}
[data-testid="stPlotlyChart"] {
    background: rgba(21,29,51,.48);
    border: 1px solid rgba(122,145,220,.16);
    border-radius: 16px;
    padding: 8px;
}
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
}
.stTabs [data-baseweb="tab"] {
    background: rgba(30,43,73,.75);
    border-radius: 9px 9px 0 0;
    padding: 9px 16px;
}
.small-muted { color: #8795B8; font-size: 12px; }
@media (max-width: 768px) {
    .hero { padding: 25px 22px; }
    .footer { padding: 24px 15px; }
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 3. HELPER FUNCTIONS
# --------------------------------------------------

def find_column(dataframe, column_name):
    """Find a column without depending on capitalization."""
    for col in dataframe.columns:
        if str(col).strip().lower() == column_name.lower():
            return col
    return None



def read_dataset(file):
    file_bytes = file.getvalue()
    extension = file.name.lower().split(".")[-1]

    if extension == "csv":
        try:
            return pd.read_csv(
                io.BytesIO(file_bytes),
                sep=None,
                engine="python"
            )
        except UnicodeDecodeError:
            return pd.read_csv(
                io.BytesIO(file_bytes),
                sep=None,
                engine="python",
                encoding="latin1"
            )

    elif extension in ["xlsx", "xls"]:
        return pd.read_excel(io.BytesIO(file_bytes))

    else:
        raise ValueError("Please upload a CSV or Excel file.")



def call_nvidia_ai(prompt, system_prompt=None):
    if not NVIDIA_API_KEY:
        return (
            "NVIDIA API key not found. "
            "Please configure NVIDIA_API_KEY in your .env file."
        )

    if system_prompt is None:
        system_prompt = (
            "You are an expert data analyst. "
            "Give accurate, clear and beginner-friendly answers. "
            "Use only the information provided in the prompt."
        )

    headers = {
        "Authorization": f"Bearer {NVIDIA_API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": NVIDIA_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.3,
        "max_tokens": 1200,
        "stream": False
    }

    try:
        response = requests.post(
            NVIDIA_API_URL,
            headers=headers,
            json=payload,
            timeout=90
        )

        response.raise_for_status()

        result = response.json()

        return result["choices"][0]["message"]["content"]

    except requests.exceptions.Timeout:
        return "The AI request timed out. Please try again."

    except requests.exceptions.RequestException as error:
        return f"AI service error: {error}"

    except Exception as error:
        return f"Unexpected error: {error}"


def create_dataset_summary(dataframe):
    numeric_summary = dataframe.describe(
        include="number"
    ).round(2).to_string()

    categorical_summary = ""

    for col in dataframe.select_dtypes(
        include=["object", "category"]
    ).columns[:10]:

        categorical_summary += (
            f"\n{col}:\n"
            f"{dataframe[col].value_counts().head(5).to_string()}\n"
        )

    missing_summary = dataframe.isnull().sum().to_string()

    summary = f"""
DATASET OVERVIEW

Rows: {len(dataframe)}
Columns: {len(dataframe.columns)}

COLUMN NAMES:
{list(dataframe.columns)}

NUMERIC SUMMARY:
{numeric_summary}

CATEGORICAL SUMMARY:
{categorical_summary}

MISSING VALUES:
{missing_summary}

DUPLICATE ROWS:
{dataframe.duplicated().sum()}
"""

    return summary


# --------------------------------------------------
# 4. SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown("## ✦ NEXUS ANALYTICS")

    st.caption("AI-Powered Data Intelligence")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "🏠 Home",
            "📈 Dashboard",
            "🧹 Data Cleaning",
            "📊 Data Visualization",
            "✨ Advanced Analytics",
            "🤖 AI Business Insights",
            "💬 Chat with Dataset"
        ]
    )

    st.divider()

    st.markdown("### 📂 Upload Dataset")

    uploaded_file = st.file_uploader(
        "Upload CSV or Excel",
        type=["csv", "xlsx", "xls"]
    )

    st.caption(
        "Supported formats: CSV, XLSX, XLS"
    )

    st.divider()

    st.markdown("### 🚀 Platform")

    st.caption("Python • Pandas • Streamlit")
    st.caption("Plotly • NVIDIA AI")


# --------------------------------------------------
# 5. LOAD DATASET
# --------------------------------------------------

if uploaded_file is not None:

    try:
        file_signature = (
            uploaded_file.name,
            len(uploaded_file.getvalue())
        )

        if st.session_state.get("file_signature") != file_signature:

            df = read_dataset(uploaded_file)

            st.session_state["df"] = df
            st.session_state["file_signature"] = file_signature
            st.session_state["chat_history"] = []

        df = st.session_state["df"]

    except Exception as error:
        st.error(f"Unable to read dataset: {error}")
        st.stop()

else:
    df = None


# --------------------------------------------------
# 6. HOME PAGE CONTENT
# --------------------------------------------------

# 7. HOME PAGE
# --------------------------------------------------

if page == "🏠 Home":

    st.markdown("""
    <div class="hero">
        <h1>🚀 AI-Powered Data Analyst Platform</h1>
        <p>Transform raw data into meaningful insights. Upload your dataset, explore dashboards, clean your data and generate AI-powered business insights.</p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Welcome to Your Data Analytics Workspace")

    st.write(
        "An intelligent analytics platform designed to help "
        "users understand, clean, visualize and analyze datasets."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### 📂")
        st.markdown("**Upload Data**")
        st.caption("Upload CSV and Excel datasets.")

    with col2:
        st.markdown("### 📊")
        st.markdown("**Explore Data**")
        st.caption("Discover patterns using interactive charts.")

    with col3:
        st.markdown("### 🤖")
        st.markdown("**AI Insights**")
        st.caption("Generate insights using NVIDIA AI.")

    st.divider()

    if df is None:

        st.info(
            "👈 Upload your CSV or Excel dataset using the sidebar "
            "to start your analysis."
        )

    else:

        st.success("Dataset successfully uploaded!")

        st.write("### Dataset Preview")

        st.dataframe(
            df.head(10),
            use_container_width=True
        )

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Rows", f"{len(df):,}")
        col2.metric("Total Columns", len(df.columns))
        col3.metric("Missing Values", int(df.isnull().sum().sum()))

# --------------------------------------------------
# 8. REQUIRE DATASET FOR OTHER PAGES
# --------------------------------------------------

if page != "🏠 Home" and df is None:

    st.warning(
        "Please upload a CSV or Excel dataset from the sidebar first."
    )


# --------------------------------------------------
# 9. PREMIUM UNIVERSAL ANALYTICS DASHBOARD
# --------------------------------------------------

if page == "📈 Dashboard" and df is not None:

    st.markdown("""
    <div class="hero">
        <h1>📈 Analytics Command Center</h1>
        <p>Explore your data, track important metrics and discover patterns with interactive analytics.</p>
    </div>
    """, unsafe_allow_html=True)

    filtered_df = df.copy()

    # Dynamic categorical filters (works with any uploaded dataset)
    categorical_columns = filtered_df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    if categorical_columns:
        st.markdown("### 🎛️ Explore with Filters")
        chosen_filters = st.multiselect(
            "Choose up to 3 columns to filter your dataset",
            categorical_columns,
            default=categorical_columns[:min(3, len(categorical_columns))],
            max_selections=3,
            key="dashboard_filter_columns"
        )

        if chosen_filters:
            filter_boxes = st.columns(len(chosen_filters))
            for index, column in enumerate(chosen_filters):
                with filter_boxes[index]:
                    options = sorted(
                        filtered_df[column].dropna().astype(str).unique().tolist()
                    )
                    selected = st.multiselect(
                        f"{column}",
                        options,
                        default=[],
                        key=f"dynamic_filter_{column}",
                        placeholder="All values"
                    )
                    if selected:
                        filtered_df = filtered_df[
                            filtered_df[column].astype(str).isin(selected)
                        ]

    st.divider()

    if filtered_df.empty:
        st.warning("No records match the selected filters. Please adjust your filters.")
        st.stop()

    # KPI overview for every dataset
    total_rows = len(filtered_df)
    total_columns = len(filtered_df.columns)
    missing_cells = int(filtered_df.isna().sum().sum())
    duplicate_rows = int(filtered_df.duplicated().sum())
    completeness = (
        max(0, (1 - missing_cells / (total_rows * total_columns)) * 100)
        if total_rows and total_columns else 0
    )

    st.markdown("### ✨ Dataset at a Glance")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Records", f"{total_rows:,}")
    k2.metric("Total Features", f"{total_columns:,}")
    k3.metric("Data Completeness", f"{completeness:.1f}%")
    k4.metric("Duplicate Rows", f"{duplicate_rows:,}")

    # Churn-specific insights only when a Churn field exists
    churn_col = find_column(filtered_df, "Churn")
    if churn_col:
        churn_values = (
            filtered_df[churn_col].astype(str).str.strip().str.lower()
        )
        churned = int((churn_values == "yes").sum())
        retained = int((churn_values == "no").sum())
        churn_rate = churned / total_rows * 100 if total_rows else 0

        st.markdown("### 💜 Customer Retention Overview")
        c1, c2, c3 = st.columns(3)
        c1.metric("Churn Rate", f"{churn_rate:.2f}%")
        c2.metric("Retained Customers", f"{retained:,}")
        c3.metric("Churned Customers", f"{churned:,}")

        left, right = st.columns(2)
        with left:
            churn_counts = pd.DataFrame({
                "Customer Status": ["Retained", "Churned"],
                "Customers": [retained, churned]
            })
            fig = px.pie(
                churn_counts, names="Customer Status", values="Customers",
                hole=0.62, title="Customer Retention Mix",
                color="Customer Status",
                color_discrete_map={"Retained": "#35D6E8", "Churned": "#9B6BFF"}
            )
            fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                              plot_bgcolor="rgba(0,0,0,0)", margin=dict(t=55, b=15))
            st.plotly_chart(fig, use_container_width=True)

        with right:
            contract_col = find_column(filtered_df, "Contract")
            if contract_col:
                churn_frame = filtered_df[[contract_col, churn_col]].copy()
                churn_frame["_status"] = churn_frame[churn_col].astype(str).str.strip().str.lower()
                rates = (
                    churn_frame.groupby(contract_col, dropna=False)["_status"]
                    .apply(lambda values: (values == "yes").mean() * 100)
                    .reset_index(name="Churn Rate")
                )
                fig = px.bar(
                    rates, x=contract_col, y="Churn Rate",
                    title="Churn Rate by Contract",
                    color="Churn Rate",
                    color_continuous_scale=["#536DFF", "#9B6BFF", "#35D6E8"],
                    text_auto=".1f"
                )
                fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                                  plot_bgcolor="rgba(0,0,0,0)", margin=dict(t=55, b=15))
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("A Contract column was not found, so contract analysis is unavailable.")

    st.divider()
    st.markdown("### 📊 Visual Data Explorer")

    numeric_columns = filtered_df.select_dtypes(include="number").columns.tolist()
    categorical_columns = filtered_df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    chart_left, chart_right = st.columns(2)

    with chart_left:
        if numeric_columns:
            selected_num = st.selectbox(
                "Choose a numerical feature",
                numeric_columns,
                key="dashboard_hist_column"
            )
            fig = px.histogram(
                filtered_df, x=selected_num, nbins=30,
                title=f"Distribution of {selected_num}",
                color_discrete_sequence=["#35D6E8"]
            )
            fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                              plot_bgcolor="rgba(0,0,0,0)", margin=dict(t=55, b=15))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("This dataset has no numerical columns for a histogram.")

    with chart_right:
        if categorical_columns:
            selected_cat = st.selectbox(
                "Choose a category",
                categorical_columns,
                key="dashboard_category_column"
            )
            counts = (
                filtered_df[selected_cat].astype(str).value_counts()
                .head(12).rename_axis(selected_cat).reset_index(name="Records")
            )
            fig = px.bar(
                counts, x=selected_cat, y="Records",
                title=f"Top values in {selected_cat}",
                color="Records",
                color_continuous_scale=["#263A78", "#536DFF", "#35D6E8"]
            )
            fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                              plot_bgcolor="rgba(0,0,0,0)", margin=dict(t=55, b=15))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("This dataset has no categorical columns for category analysis.")

    if len(numeric_columns) >= 2:
        st.markdown("### 🔗 Feature Relationship")
        x_col = st.selectbox("X-axis", numeric_columns, index=0, key="dash_scatter_x")
        y_options = [column for column in numeric_columns if column != x_col]
        y_col = st.selectbox("Y-axis", y_options, index=0, key="dash_scatter_y")
        color_options = ["None"] + categorical_columns
        color_col = st.selectbox("Color points by (optional)", color_options, key="dash_scatter_color")
        scatter_data = filtered_df
        if len(scatter_data) > 5000:
            scatter_data = scatter_data.sample(5000, random_state=42)
        fig = px.scatter(
            scatter_data, x=x_col, y=y_col,
            color=None if color_col == "None" else color_col,
            title=f"{x_col} vs {y_col}",
            opacity=0.72,
            color_discrete_sequence=["#9B6BFF", "#35D6E8", "#536DFF"]
        )
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

    with st.expander("🔎 Preview filtered dataset"):
        st.dataframe(filtered_df.head(100), use_container_width=True)

    st.markdown("### 📥 Export Your Analysis Data")
    csv_data = filtered_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download Filtered Dataset (CSV)",
        data=csv_data,
        file_name="filtered_dashboard_data.csv",
        mime="text/csv",
        use_container_width=True
    )


# 10. DATA CLEANING ASSISTANT
# --------------------------------------------------

if page == "🧹 Data Cleaning" and df is not None:

    st.subheader("🧹 AI Data Cleaning Assistant")

    st.write(
        "Check missing values, duplicate records, "
        "column types and possible data quality issues."
    )

    missing_count = int(df.isnull().sum().sum())
    duplicate_count = int(df.duplicated().sum())

    c1, c2, c3 = st.columns(3)

    c1.metric("Missing Values", missing_count)
    c2.metric("Duplicate Rows", duplicate_count)
    c3.metric("Total Records", len(df))

    st.markdown("### Missing Values by Column")

    missing_data = df.isnull().sum().reset_index()
    missing_data.columns = ["Column", "Missing Values"]

    missing_data = missing_data[
        missing_data["Missing Values"] > 0
    ]

    if len(missing_data) > 0:
        st.dataframe(missing_data, use_container_width=True)
    else:
        st.success("No missing values found!")

    st.markdown("### Column Data Types")

    dtype_data = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values
    })

    st.dataframe(dtype_data, use_container_width=True)

    st.markdown("### Statistical Summary")

    st.dataframe(
        df.describe(include="all").transpose(),
        use_container_width=True
    )

    st.divider()

    st.markdown("### 🤖 AI Cleaning Suggestions")

    if st.button("Generate AI Cleaning Suggestions"):

        cleaning_prompt = f"""
        Analyze this dataset quality report.

        Rows: {len(df)}
        Columns: {len(df.columns)}
        Missing values: {missing_count}
        Duplicate rows: {duplicate_count}

        Missing values by column:
        {df.isnull().sum().to_string()}

        Data types:
        {df.dtypes.to_string()}

        Give practical cleaning suggestions.
        Do not invent data values.
        """

        with st.spinner("AI is analyzing data quality..."):

            result = call_nvidia_ai(cleaning_prompt)

        st.markdown("### AI Recommendations")
        st.write(result)

    st.divider()

    st.markdown("### 🧽 Clean Dataset")

    cleaned_df = df.copy()

    cleaned_df = cleaned_df.drop_duplicates()

    total_charges_col = find_column(
        cleaned_df,
        "TotalCharges"
    )

    tenure_col = find_column(
        cleaned_df,
        "tenure"
    )

    handled_invalid = 0

    if total_charges_col:

        original_values = cleaned_df[total_charges_col]

        converted_values = pd.to_numeric(
            original_values.astype(str).str.strip(),
            errors="coerce"
        )

        handled_invalid = int(converted_values.isna().sum())

        if tenure_col:

            zero_tenure = pd.to_numeric(
                cleaned_df[tenure_col],
                errors="coerce"
            ) == 0

            converted_values = converted_values.mask(
                converted_values.isna() & zero_tenure,
                0.0
            )

        cleaned_df[total_charges_col] = converted_values

    st.markdown("### Before vs After Cleaning")

    before, after = st.columns(2)

    with before:

        st.markdown("**Original Dataset**")

        st.metric(
            "Missing Values",
            int(df.isnull().sum().sum())
        )

        st.metric(
            "Duplicate Rows",
            int(df.duplicated().sum())
        )

    with after:

        st.markdown("**Cleaned Dataset**")

        st.metric(
            "Missing Values",
            int(cleaned_df.isnull().sum().sum())
        )

        st.metric(
            "Duplicate Rows",
            int(cleaned_df.duplicated().sum())
        )

    if total_charges_col:

        st.info(
            f"TotalCharges invalid/blank values handled: {handled_invalid}. "
            "Only zero-tenure records are filled with 0.0; "
            "other missing values remain for review."
        )

    st.markdown("### Download Cleaned Dataset")

    cleaned_csv = cleaned_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "📥 Download Cleaned CSV",
        data=cleaned_csv,
        file_name="cleaned_dataset.csv",
        mime="text/csv"
    )

    excel_buffer = io.BytesIO()

    with pd.ExcelWriter(
        excel_buffer,
        engine="openpyxl"
    ) as writer:

        cleaned_df.to_excel(
            writer,
            index=False,
            sheet_name="Cleaned Data"
        )

    st.download_button(
        "📥 Download Cleaned Excel",
        data=excel_buffer.getvalue(),
        file_name="cleaned_dataset.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )


# --------------------------------------------------
# 11. DATA VISUALIZATION
# --------------------------------------------------

if page == "📊 Data Visualization" and df is not None:

    st.subheader("📊 Interactive Data Visualization")

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_columns = df.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    st.markdown("### Histogram")

    if numeric_columns:

        selected_column = st.selectbox(
            "Choose numerical column",
            numeric_columns
        )

        fig = px.histogram(
            df,
            x=selected_column,
            title=f"Distribution of {selected_column}",
            color_discrete_sequence=["#35D6E8"]
        )

        fig.update_layout(template="plotly_dark")

        st.plotly_chart(fig, use_container_width=True)

    else:
        st.info("No numerical columns available.")

    st.divider()

    st.markdown("### Categorical Analysis")

    if categorical_columns:

        selected_category = st.selectbox(
            "Choose categorical column",
            categorical_columns
        )

        category_counts = (
            df[selected_category]
            .astype(str)
            .value_counts()
            .head(15)
            .reset_index()
        )

        category_counts.columns = [
            selected_category,
            "Count"
        ]

        fig = px.bar(
            category_counts,
            x=selected_category,
            y="Count",
            title=f"{selected_category} Distribution",
            color="Count",
            color_continuous_scale=["#263A78", "#536DFF", "#35D6E8"]
        )

        fig.update_layout(template="plotly_dark")

        st.plotly_chart(fig, use_container_width=True)

    else:
        st.info("No categorical columns available.")

    st.divider()

    st.markdown("### Correlation Heatmap")

    if len(numeric_columns) >= 2:

        correlation = df[numeric_columns].corr()

        fig = px.imshow(
            correlation,
            text_auto=".2f",
            color_continuous_scale=["#9B6BFF", "#202B4A", "#35D6E8"],
            title="Feature Correlation Heatmap"
        )

        fig.update_layout(template="plotly_dark")

        st.plotly_chart(fig, use_container_width=True)

    else:
        st.info("At least two numerical columns are required.")

# --------------------------------------------------
# 12. ADVANCED ANALYTICS STUDIO
# --------------------------------------------------

if page == "✨ Advanced Analytics" and df is not None:

    st.markdown("""
    <div class="hero">
        <h1>✨ Advanced Analytics Studio</h1>
        <p>Discover distributions, compare categories and explore relationships in your dataset with interactive visual analytics.</p>
    </div>
    """, unsafe_allow_html=True)

    numeric_columns = df.select_dtypes(include="number").columns.tolist()
    categorical_columns = df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    # Summary metrics
    total_cells = int(df.shape[0] * df.shape[1])
    filled_cells = total_cells - int(df.isna().sum().sum())
    completeness = (filled_cells / total_cells * 100) if total_cells else 0
    a, b, c, d = st.columns(4)
    a.metric("Total Records", f"{len(df):,}")
    b.metric("Numerical Features", f"{len(numeric_columns):,}")
    c.metric("Categorical Features", f"{len(categorical_columns):,}")
    d.metric("Data Completeness", f"{completeness:.1f}%")

    st.divider()
    tab1, tab2, tab3 = st.tabs([
        "📊 Distribution Analysis", "🔎 Relationship Analysis", "🧩 Category Analysis"
    ])

    with tab1:
        st.markdown("### Numerical distribution")
        if numeric_columns:
            chosen_num = st.selectbox(
                "Choose a numerical feature", numeric_columns, key="advanced_distribution_col"
            )
            chart_left, chart_right = st.columns(2)
            with chart_left:
                fig = px.histogram(
                    df, x=chosen_num, nbins=35, marginal="box",
                    title=f"Distribution of {chosen_num}",
                    color_discrete_sequence=["#536DFF"]
                )
                fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                                  plot_bgcolor="rgba(0,0,0,0)", height=430)
                st.plotly_chart(fig, use_container_width=True)
            with chart_right:
                fig = px.box(
                    df, y=chosen_num, points="outliers",
                    title=f"Outlier overview: {chosen_num}",
                    color_discrete_sequence=["#35D6E8"]
                )
                fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                                  plot_bgcolor="rgba(0,0,0,0)", height=430)
                st.plotly_chart(fig, use_container_width=True)
            st.markdown("#### Statistical profile")
            st.dataframe(df[chosen_num].describe().to_frame("Value").round(3),
                         use_container_width=True)
        else:
            st.info("This dataset has no numerical columns to analyze.")

    with tab2:
        st.markdown("### Feature relationships")
        if len(numeric_columns) >= 2:
            x_col = st.selectbox("X-axis feature", numeric_columns, key="advanced_x")
            y_options = [col for col in numeric_columns if col != x_col]
            y_col = st.selectbox("Y-axis feature", y_options, key="advanced_y")
            color_options = ["None"] + categorical_columns
            color_col = st.selectbox("Color points by (optional)", color_options,
                                     key="advanced_color")
            plot_cols = [x_col, y_col] + ([color_col] if color_col != "None" else [])
            plot_data = df[plot_cols].dropna()
            if len(plot_data) > 5000:
                plot_data = plot_data.sample(5000, random_state=42)
            fig = px.scatter(
                plot_data, x=x_col, y=y_col,
                color=None if color_col == "None" else color_col,
                title=f"Relationship between {x_col} and {y_col}",
                opacity=0.72,
                color_discrete_sequence=["#536DFF", "#9B6BFF", "#35D6E8", "#55D6C2"],
                trendline="ols" if len(plot_data) >= 3 else None
            )
            fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                              plot_bgcolor="rgba(0,0,0,0)", height=550)
            st.plotly_chart(fig, use_container_width=True)
            st.caption("For large datasets, up to 5,000 rows are sampled for a responsive chart.")
        else:
            st.info("At least two numerical columns are needed for relationship analysis.")

        if len(numeric_columns) >= 2:
            st.markdown("### Correlation matrix")
            corr = df[numeric_columns].corr(numeric_only=True)
            fig = px.imshow(
                corr, text_auto=".2f", aspect="auto",
                color_continuous_scale=["#9B6BFF", "#202B4A", "#35D6E8"],
                zmin=-1, zmax=1, title="Correlation between numerical features"
            )
            fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                              height=max(420, min(760, 45 * len(numeric_columns))))
            st.plotly_chart(fig, use_container_width=True)

    with tab3:
        st.markdown("### Categorical breakdown")
        if categorical_columns:
            chosen_cat = st.selectbox(
                "Choose a category", categorical_columns, key="advanced_category_col"
            )
            top_n = st.slider("Number of categories to display", 5, 25, 10,
                              key="advanced_top_n")
            counts = (df[chosen_cat].fillna("Missing").astype(str)
                      .value_counts().head(top_n).rename_axis("Category")
                      .reset_index(name="Records"))
            fig = px.bar(
                counts, x="Records", y="Category", orientation="h",
                title=f"Top {top_n} values in {chosen_cat}", text="Records",
                color="Records",
                color_continuous_scale=["#263A78", "#536DFF", "#35D6E8"]
            )
            fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                              plot_bgcolor="rgba(0,0,0,0)", height=500,
                              yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("This dataset has no categorical columns to analyze.")

    st.divider()
    st.caption("Insight tip: Correlation shows association, not proof of cause and effect.")

# 13. AI BUSINESS INSIGHTS
# --------------------------------------------------

if page == "🤖 AI Business Insights" and df is not None:

    st.subheader("🤖 AI-Powered Business Insights")

    st.write(
        "Generate meaningful business insights "
        "from your uploaded dataset using NVIDIA AI."
    )

    churn_col = find_column(df, "Churn")

    if churn_col:

        churn_values = (
            df[churn_col]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        churn_rate = (
            (churn_values == "yes").mean() * 100
        )

        st.metric(
            "Customer Churn Rate",
            f"{churn_rate:.2f}%"
        )

    st.markdown("### Dataset Summary")

    st.dataframe(
        df.describe(include="all").transpose(),
        use_container_width=True
    )

    if st.button("✨ Generate AI Business Insights"):

        summary = create_dataset_summary(df)

        extra_summary = ""

        if churn_col:

            contract_col = find_column(df, "Contract")
            tenure_col = find_column(df, "tenure")

            temp = df.copy()

            temp["_churn"] = (
                temp[churn_col]
                .astype(str)
                .str.strip()
                .str.lower()
            )

            if contract_col:

                contract_rates = (
                    temp.groupby(contract_col)["_churn"]
                    .apply(lambda values: (values == "yes").mean() * 100)
                )

                extra_summary += (
                    "\nCONTRACT-WISE CHURN RATES:\n"
                    + contract_rates.round(2).to_string()
                )

            if tenure_col:

                tenure_values = pd.to_numeric(
                    temp[tenure_col],
                    errors="coerce"
                )

                tenure_summary = temp.assign(
                    _tenure=tenure_values
                ).groupby("_churn")["_tenure"].mean()

                extra_summary += (
                    "\nAVERAGE TENURE BY CHURN STATUS:\n"
                    + tenure_summary.round(2).to_string()
                )

        prompt = f"""
        Analyze this dataset and provide business insights.

        {summary}

        Additional analysis:
        {extra_summary}

        Provide:
        1. Five important insights.
        2. Important trends.
        3. Possible business problems.
        4. Practical recommendations.
        5. A short conclusion.

        Only use the supplied statistics.
        Do not invent numbers.
        """

        with st.spinner("NVIDIA AI is generating insights..."):

            insights = call_nvidia_ai(prompt)

        st.markdown("### ✨ Generated Business Insights")
        st.write(insights)


# --------------------------------------------------
# 14. AI CHAT WITH DATASET
# --------------------------------------------------

if page == "💬 Chat with Dataset" and df is not None:

    st.subheader("💬 AI Chat with Your Dataset")

    st.write(
        "Ask questions about your dataset "
        "and receive AI-powered explanations."
    )

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    # Display previous chat

    for message in st.session_state["chat_history"]:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    user_question = st.chat_input(
        "Ask something about your dataset..."
    )

    if user_question:

        st.session_state["chat_history"].append({
            "role": "user",
            "content": user_question
        })

        with st.chat_message("user"):
            st.markdown(user_question)

        summary = create_dataset_summary(df)

        churn_col = find_column(df, "Churn")
        contract_col = find_column(df, "Contract")
        tenure_col = find_column(df, "tenure")

        extra_summary = ""

        if churn_col and contract_col:

            temp = df.copy()

            temp["_churn"] = (
                temp[churn_col]
                .astype(str)
                .str.strip()
                .str.lower()
            )

            rates = (
                temp.groupby(contract_col)["_churn"]
                .apply(lambda values: (values == "yes").mean() * 100)
            )

            extra_summary = (
                "\nCONTRACT CHURN RATES:\n"
                + rates.round(2).to_string()
            )

        if churn_col and tenure_col:

            temp = df.copy()

            temp["_churn"] = (
                temp[churn_col]
                .astype(str)
                .str.strip()
                .str.lower()
            )

            temp["_tenure"] = pd.to_numeric(
                temp[tenure_col],
                errors="coerce"
            )

            averages = (
                temp.groupby("_churn")["_tenure"]
                .mean()
            )

            extra_summary += (
                "\nAVERAGE TENURE BY CHURN:\n"
                + averages.round(2).to_string()
            )

        prompt = f"""
        DATASET INFORMATION:

        {summary}

        Additional statistics:
        {extra_summary}

        USER QUESTION:
        {user_question}

        Answer clearly and accurately.
        Use only the supplied dataset summary.
        If the answer is not available, say so.
        """

        with st.chat_message("assistant"):

            with st.spinner("AI is thinking..."):

                answer = call_nvidia_ai(
                    prompt,
                    system_prompt=(
                        "You are an expert data analyst assistant. "
                        "Answer based only on the supplied aggregated "
                        "dataset statistics. Never invent values. "
                        "Never claim to have inspected individual records."
                    )
                )

            st.markdown(answer)

        st.session_state["chat_history"].append({
            "role": "assistant",
            "content": answer
        })

    if st.button("Clear Chat History"):

        st.session_state["chat_history"] = []
        st.rerun()


# --------------------------------------------------
# 15. PROFESSIONAL FOOTER
# --------------------------------------------------

st.markdown("""
<div class="footer">
    <h3>✦ AI-Powered Data Analyst Platform</h3>
    <p>Analyze Smarter • Discover Insights • Make Data-Driven Decisions</p>
    <div class="social-links">
        <a
  href="https://mail.google.com/mail/?view=cm&fs=1&to=anjanavakkalanka01@gmail.com"
  target="_blank"
  rel="noopener noreferrer"
>
  Email
</a>
        <a href="https://www.linkedin.com/in/anjana-vakkalanka"
           target="_blank" rel="noopener noreferrer">in Connect on LinkedIn</a>
    </div>
    <p><strong>Developed by Anjana Vakkalanka</strong></p>
    <p class="small-muted">© 2026 Anjana Vakkalanka. All Rights Reserved.</p>
</div>
""", unsafe_allow_html=True)

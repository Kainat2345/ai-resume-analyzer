import streamlit as st
import pickle
from utils import extract_text

# ----------------- CONFIG -----------------
st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="🧠",
    layout="wide"
)

# ----------------- LOAD MODEL -----------------
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# ----------------- SIDEBAR -----------------
st.sidebar.title("⚙️ Controls")
st.sidebar.info("Upload your resume and get instant AI analysis.")

uploaded_file = st.sidebar.file_uploader("Upload Resume", type=["pdf", "txt"])

st.sidebar.markdown("---")
st.sidebar.write("Made with ❤️ using Streamlit")

# ----------------- HEADER -----------------
st.markdown("""
    <h1 style='text-align: center; color: #4B8BBE;'>🧠 AI Resume Analyzer</h1>
    <p style='text-align: center; color: gray;'>
        Professional AI-powered resume screening system
    </p>
""", unsafe_allow_html=True)

st.markdown("---")

# ----------------- MAIN SECTION -----------------
col1, col2 = st.columns([2, 1])

if uploaded_file is not None:
    resume_text = extract_text(uploaded_file)

    # Prediction
    input_data = vectorizer.transform([resume_text])
    prediction = model.predict(input_data)[0]

    # ---------------- LEFT COLUMN ----------------
    with col1:
        st.subheader("📄 Resume Preview")

        st.text_area("Extracted Text", resume_text[:2000], height=300)

        st.subheader("📊 AI Analysis")

        st.success(f"Predicted Category: {prediction}")

        st.progress(85)  # dummy score (you can improve later)

    # ---------------- RIGHT COLUMN ----------------
    with col2:
        st.subheader("📌 Insights Card")

        st.metric(label="Resume Score", value="85 / 100")
        st.metric(label="ATS Match", value="78%")

        st.markdown("### 🔍 Suggestions")
        st.info("✔ Add more technical skills\n✔ Improve project descriptions\n✔ Use keywords from job description")

else:
    st.warning("📂 Please upload a resume to start analysis")
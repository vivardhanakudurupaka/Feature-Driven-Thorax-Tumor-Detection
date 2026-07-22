import streamlit as st
import cv2
import numpy as np
from PIL import Image
import plotly.graph_objects as go
from tensorflow.keras.models import load_model
import base64
import os
import pandas as pd
from datetime import datetime
import io

# ===================== FEATURE EXTRACTION =====================
def extract_features(mask, gray_image):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None

    largest_contour = max(contours, key=cv2.contourArea)

    area = cv2.contourArea(largest_contour)
    perimeter = cv2.arcLength(largest_contour, True)

    if area > 0:
        compactness = (perimeter ** 2) / (4 * np.pi * area)
    else:
        compactness = 0

    tumor_pixels = gray_image[mask > 0]
    mean_intensity = np.mean(tumor_pixels) if len(tumor_pixels) > 0 else 0

    return area, perimeter, compactness, mean_intensity

# ===================== REPORT GENERATION FUNCTION =====================
def generate_html_report(patient_name, patient_age, patient_gender, analysis_results, image_data=None):
    """Generate an HTML report that can be downloaded"""
    
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    report_id = f"MS{datetime.now().strftime('%Y%m%d%H%M%S')}"
    
    # Determine colors based on results
    if analysis_results['tumor_status'] == "Not Detected":
        status_color = "#4CAF50"
        status_icon = "✅"
    elif analysis_results['tumor_type'] == "Benign":
        status_color = "#FFC107"
        status_icon = "⚠️"
    else:
        status_color = "#F44336"
        status_icon = "🔴"
    
    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Medical Analysis Report - MediScan AI</title>
        <style>
            body {{
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
                margin: 0;
                padding: 20px;
            }}
            .report-container {{
                max-width: 1000px;
                margin: 0 auto;
                background: white;
                border-radius: 30px;
                box-shadow: 0 20px 60px rgba(0,0,0,0.3);
                overflow: hidden;
            }}
            .header {{
                background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
                color: white;
                padding: 30px;
                text-align: center;
            }}
            .header h1 {{
                margin: 0;
                font-size: 36px;
                font-weight: 600;
            }}
            .header p {{
                margin: 10px 0 0;
                opacity: 0.9;
                font-size: 18px;
            }}
            .report-id {{
                background: rgba(255,255,255,0.2);
                padding: 10px;
                border-radius: 50px;
                display: inline-block;
                margin-top: 15px;
                font-size: 14px;
            }}
            .content {{
                padding: 40px;
            }}
            .info-grid {{
                display: grid;
                grid-template-columns: repeat(2, 1fr);
                gap: 20px;
                margin-bottom: 30px;
                background: #f8f9fa;
                padding: 25px;
                border-radius: 20px;
            }}
            .info-item {{
                display: flex;
                flex-direction: column;
            }}
            .info-label {{
                font-size: 14px;
                color: #666;
                margin-bottom: 5px;
            }}
            .info-value {{
                font-size: 18px;
                font-weight: 600;
                color: #333;
            }}
            .result-card {{
                background: linear-gradient(135deg, #f5f7fa 0%, #e9ecef 100%);
                border-radius: 20px;
                padding: 30px;
                margin-bottom: 30px;
                border-left: 8px solid {status_color};
            }}
            .status-badge {{
                display: inline-block;
                padding: 10px 25px;
                border-radius: 50px;
                font-weight: 600;
                font-size: 20px;
                background: {status_color};
                color: white;
                margin-bottom: 20px;
            }}
            .metric-grid {{
                display: grid;
                grid-template-columns: repeat(4, 1fr);
                gap: 15px;
                margin: 30px 0;
            }}
            .metric-item {{
                background: white;
                padding: 20px;
                border-radius: 15px;
                text-align: center;
                box-shadow: 0 5px 15px rgba(0,0,0,0.1);
            }}
            .metric-value {{
                font-size: 24px;
                font-weight: 700;
                color: #667eea;
                margin: 10px 0;
            }}
            .metric-label {{
                font-size: 14px;
                color: #666;
            }}
            .interpretation {{
                background: #fff3e0;
                padding: 25px;
                border-radius: 15px;
                margin: 30px 0;
                border-left: 5px solid #ff9800;
            }}
            .recommendations {{
                background: #e8f5e9;
                padding: 25px;
                border-radius: 15px;
                margin: 30px 0;
                border-left: 5px solid #4CAF50;
            }}
            .footer {{
                background: #333;
                color: white;
                padding: 20px;
                text-align: center;
                font-size: 12px;
            }}
            .disclaimer {{
                background: #ffebee;
                padding: 15px;
                border-radius: 10px;
                margin-top: 30px;
                font-size: 12px;
                color: #c62828;
                border-left: 5px solid #f44336;
            }}
        </style>
    </head>
    <body>
        <div class="report-container">
            <div class="header">
                <h1>🔬 MediScan AI Medical Report</h1>
                <p>Advanced Breast Tumor Detection & Analysis</p>
                <div class="report-id">Report ID: {report_id}</div>
            </div>
            
            <div class="content">
                <div class="info-grid">
                    <div class="info-item">
                        <span class="info-label">Patient Name</span>
                        <span class="info-value">{patient_name}</span>
                    </div>
                    <div class="info-item">
                        <span class="info-label">Age / Gender</span>
                        <span class="info-value">{patient_age} years / {patient_gender}</span>
                    </div>
                    <div class="info-item">
                        <span class="info-label">Report Date</span>
                        <span class="info-value">{timestamp}</span>
                    </div>
                    <div class="info-item">
                        <span class="info-label">Analysis Type</span>
                        <span class="info-value">AI-Powered Tumor Detection</span>
                    </div>
                </div>
                
                <div class="result-card">
                    <div class="status-badge">{status_icon} {analysis_results['tumor_status']}</div>
                    <h2>Analysis Summary</h2>
                    <p><strong>Tumor Type:</strong> {analysis_results['tumor_type']}</p>
                    <p><strong>Risk Level:</strong> {analysis_results['risk_level']}</p>
                    <p><strong>Confidence:</strong> {analysis_results['confidence']:.1f}%</p>
                </div>
    """
    
    # Add measurements if available
    if analysis_results.get('measurements'):
        html_content += f"""
                <h3>Quantitative Measurements</h3>
                <div class="metric-grid">
                    <div class="metric-item">
                        <div class="metric-label">Area</div>
                        <div class="metric-value">{analysis_results['measurements']['area']:.1f}</div>
                        <div>px²</div>
                    </div>
                    <div class="metric-item">
                        <div class="metric-label">Perimeter</div>
                        <div class="metric-value">{analysis_results['measurements']['perimeter']:.1f}</div>
                        <div>px</div>
                    </div>
                    <div class="metric-item">
                        <div class="metric-label">Irregularity</div>
                        <div class="metric-value">{analysis_results['measurements']['compactness']:.2f}</div>
                        <div>score</div>
                    </div>
                    <div class="metric-item">
                        <div class="metric-label">Mean Intensity</div>
                        <div class="metric-value">{analysis_results['measurements']['mean_intensity']:.1f}</div>
                        <div>value</div>
                    </div>
                </div>
        """
    
    # Add interpretation based on results
    if analysis_results['tumor_status'] == "Not Detected":
        interpretation = """
        <div class="interpretation">
            <h3>📋 Clinical Interpretation</h3>
            <p><strong>FINDING:</strong> No suspicious masses or tumors were detected in the analyzed image.</p>
            <p>The tissue appears normal with regular patterns and no signs of abnormal growth. This is a reassuring finding.</p>
        </div>
        
        <div class="recommendations">
            <h3>✅ Recommendations</h3>
            <ul>
                <li>Continue with routine screening as recommended by your healthcare provider</li>
                <li>Maintain regular self-examinations</li>
                <li>Follow up with your doctor during scheduled appointments</li>
                <li>Report any new symptoms or changes promptly</li>
            </ul>
        </div>
        """
    elif analysis_results['tumor_type'] == "Benign":
        interpretation = """
        <div class="interpretation">
            <h3>📋 Clinical Interpretation</h3>
            <p><strong>FINDING:</strong> A benign (non-cancerous) growth has been detected.</p>
            <p>Benign tumors are not cancerous and typically grow slowly without invading nearby tissues. While not immediately dangerous, they should be monitored.</p>
        </div>
        
        <div class="recommendations">
            <h3>📋 Recommendations</h3>
            <ul>
                <li>Consult with your healthcare provider for proper evaluation</li>
                <li>Regular monitoring may be recommended to track any changes</li>
                <li>Discuss potential treatment options if the tumor causes symptoms</li>
                <li>Continue regular screening for early detection of any new findings</li>
            </ul>
        </div>
        """
    else:
        interpretation = """
        <div class="interpretation">
            <h3>📋 Clinical Interpretation</h3>
            <p><strong>FINDING:</strong> Features suspicious for malignancy have been detected.</p>
            <p>The analysis shows characteristics commonly associated with malignant tumors. Immediate clinical correlation is required.</p>
        </div>
        
        <div class="recommendations">
            <h3>⚠️ URGENT Recommendations</h3>
            <ul>
                <li><strong>SCHEDULE AN APPOINTMENT WITH YOUR DOCTOR IMMEDIATELY</strong></li>
                <li>Bring this report to your healthcare provider</li>
                <li>Further diagnostic tests (biopsy, additional imaging) may be necessary</li>
                <li>Do not panic - early detection significantly improves outcomes</li>
            </ul>
        </div>
        """
    
    html_content += interpretation
    
    # Add disclaimer
    html_content += """
                <div class="disclaimer">
                    <strong>MEDICAL DISCLAIMER:</strong> This report is generated by an artificial intelligence system 
                    and is intended for informational purposes only. It should not be considered as a definitive medical 
                    diagnosis. Always consult with a qualified healthcare professional for proper medical advice, 
                    diagnosis, and treatment. The analysis results should be reviewed by a licensed physician.
                </div>
            </div>
            
            <div class="footer">
                <p>© 2024 MediScan AI - Advanced Medical Imaging Solutions</p>
                <p>This report was generated on {timestamp}</p>
            </div>
        </div>
    </body>
    </html>
    """
    
    return html_content

# ===================== LOAD MODELS =====================
model = load_model("model.h5")
seg_model = load_model("segmentation_model_v2.h5")
classes = ["Benign", "Malignant", "Normal"]

# ===================== PAGE CONFIG =====================
st.set_page_config(
    page_title="Thorax Tumor Early Detection | MediScan AI",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ===================== BACKGROUND FUNCTION =====================
def set_background(image_file):
    if not os.path.exists(image_file):
        return
    with open(image_file, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()

    st.markdown(f"""
    <style>
    [data-testid="stAppViewContainer"] {{
        background: linear-gradient(135deg, rgba(255,255,255,0.95), rgba(240,248,255,0.95)),
                    url("data:image/jpg;base64,{encoded}") no-repeat center center fixed;
        background-size: cover;
        background-blend-mode: overlay;
    }}

    [data-testid="stHeader"] {{
        background: rgba(0,0,0,0);
    }}
    
    .stApp {{
        background: transparent;
    }}
    </style>
    """, unsafe_allow_html=True)

set_background("background.jpg")

# ===================== GLOBAL PROFESSIONAL STYLING =====================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* Global Styles */
html, body, [class*="css"] {
    font-family: 'Inter', 'Segoe UI', sans-serif;
    color: #1a2b3c;
}

/* Main container styling */
.block-container {
    background: rgba(255, 255, 255, 0.85);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    padding: 2rem;
    border-radius: 30px;
    box-shadow: 0 20px 50px rgba(0, 20, 40, 0.2);
    margin: 1rem auto;
    max-width: 1400px;
    border: 1px solid rgba(255,255,255,0.3);
}

/* Typography */
h1, h2, h3, h4 {
    color: #1e3a5f;
    font-weight: 600;
    letter-spacing: -0.02em;
}

/* Header styling */
.title-box {
    background: linear-gradient(135deg, #1e3a5f, #2b5a8c);
    padding: 2.5rem;
    border-radius: 25px;
    text-align: center;
    color: white;
    margin-bottom: 2rem;
    box-shadow: 0 15px 30px rgba(0, 50, 100, 0.3);
    border: 1px solid rgba(255,255,255,0.2);
}

.title-box h1 {
    margin: 0;
    font-size: 3rem;
    font-weight: 700;
    color: white;
}

.title-box p {
    font-size: 1.2rem;
    opacity: 0.95;
    margin-top: 0.5rem;
}

/* Feature cards */
.feature-card {
    background: linear-gradient(135deg, #ffffff, #f8faff);
    padding: 2rem;
    border-radius: 20px;
    text-align: center;
    box-shadow: 0 10px 25px rgba(0, 30, 60, 0.1);
    border: 1px solid rgba(79, 172, 254, 0.2);
    transition: transform 0.3s ease, box-shadow 0.3s ease;
    height: 100%;
}

.feature-card:hover {
    transform: translateY(-5px);
    box-shadow: 0 20px 35px rgba(30, 58, 95, 0.15);
    border-color: #4facfe;
}

.feature-card h3 {
    color: #1e3a5f;
    font-size: 1.4rem;
    margin-bottom: 0.8rem;
}

.feature-card p {
    color: #5a6b7c;
    font-size: 1rem;
    line-height: 1.5;
}

/* Upload section */
.upload-box {
    background: linear-gradient(135deg, #ffffff, #f5f9ff);
    padding: 2.5rem;
    border-radius: 25px;
    box-shadow: 0 15px 35px rgba(0, 40, 80, 0.15);
    text-align: center;
    margin: 2rem 0;
    border: 2px dashed #4facfe;
    transition: all 0.3s ease;
}

.upload-box:hover {
    border-color: #ff6b9d;
    background: #ffffff;
}

.upload-title {
    font-size: 2rem;
    font-weight: 600;
    color: #1e3a5f;
    margin-bottom: 0.5rem;
}

.upload-subtext {
    color: #5a6b7c;
    font-size: 1rem;
    margin-bottom: 1.5rem;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: linear-gradient(135deg, #ffffff, #f8faff);
    padding: 1.5rem;
    border-radius: 18px;
    box-shadow: 0 8px 20px rgba(0, 30, 60, 0.1);
    border: 1px solid rgba(79, 172, 254, 0.2);
}

[data-testid="stMetric"] label {
    color: #1e3a5f !important;
    font-weight: 600 !important;
    font-size: 1rem !important;
}

[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #2b5a8c !important;
    font-weight: 700 !important;
    font-size: 1.8rem !important;
}

/* Expander styling */
.streamlit-expanderHeader {
    background: linear-gradient(135deg, #f8faff, #ffffff);
    border-radius: 15px;
    font-weight: 600;
    color: #1e3a5f;
    padding: 1rem;
    border: 1px solid rgba(79, 172, 254, 0.2);
}

.streamlit-expanderContent {
    background: rgba(255,255,255,0.7);
    backdrop-filter: blur(5px);
    border-radius: 0 0 15px 15px;
    padding: 1.5rem;
    border: 1px solid rgba(79, 172, 254, 0.2);
    border-top: none;
}

/* Button styling */
.stButton > button {
    background: linear-gradient(135deg, #1e3a5f, #2b5a8c);
    color: white;
    border: none;
    padding: 0.8rem 2rem;
    border-radius: 50px;
    font-weight: 600;
    font-size: 1rem;
    transition: all 0.3s ease;
    width: auto;
    border: 1px solid rgba(255,255,255,0.2);
}

.stButton > button:hover {
    background: linear-gradient(135deg, #2b5a8c, #1e3a5f);
    transform: translateY(-2px);
    box-shadow: 0 10px 25px rgba(30, 58, 95, 0.3);
}

/* Download button specific */
.stDownloadButton > button {
    background: linear-gradient(135deg, #4CAF50, #45a049);
}

.stDownloadButton > button:hover {
    background: linear-gradient(135deg, #45a049, #4CAF50);
}

/* Image containers */
.stImage {
    border-radius: 20px;
    overflow: hidden;
    box-shadow: 0 10px 25px rgba(0, 0, 0, 0.1);
    border: 1px solid rgba(255,255,255,0.3);
}

/* Divider styling */
hr {
    margin: 2rem 0;
    border: none;
    height: 2px;
    background: linear-gradient(90deg, transparent, #4facfe, #ff6b9d, transparent);
}

/* Info message styling */
.stAlert {
    background: linear-gradient(135deg, #e3f2fd, #bbdefb);
    color: #1e3a5f;
    border-radius: 15px;
    border-left: 5px solid #2196F3;
    padding: 1rem;
}

/* Success message */
.stSuccess {
    background: linear-gradient(135deg, #e8f5e9, #c8e6c9);
    color: #1e3a5f;
    border-radius: 15px;
    border-left: 5px solid #4CAF50;
}

/* Patient info form */
.patient-info-form {
    background: linear-gradient(135deg, #f8faff, #ffffff);
    padding: 2rem;
    border-radius: 20px;
    margin: 1rem 0;
    border: 1px solid rgba(79, 172, 254, 0.2);
}

/* Status badges */
.status-badge {
    display: inline-block;
    padding: 0.5rem 1.5rem;
    border-radius: 50px;
    font-weight: 600;
    font-size: 1.1rem;
}

.status-normal {
    background: #e8f5e9;
    color: #2e7d32;
    border: 1px solid #81c784;
}

.status-benign {
    background: #fff3e0;
    color: #f57c00;
    border: 1px solid #ffb74d;
}

.status-malignant {
    background: #ffebee;
    color: #c62828;
    border: 1px solid #ef5350;
}

/* Responsive design */
@media (max-width: 768px) {
    .block-container {
        padding: 1rem;
    }
    
    .title-box h1 {
        font-size: 2rem;
    }
    
    .title-box p {
        font-size: 1rem;
    }
    
    .feature-card {
        margin-bottom: 1rem;
    }
}

/* Animations */
@keyframes fadeIn {
    from { opacity: 0; transform: translateY(20px); }
    to { opacity: 1; transform: translateY(0); }
}

.fade-in {
    animation: fadeIn 0.6s ease forwards;
}

/* Loading spinner */
.loading-spinner {
    width: 50px;
    height: 50px;
    border: 4px solid #f3f3f3;
    border-top: 4px solid #1e3a5f;
    border-radius: 50%;
    animation: spin 1s linear infinite;
    margin: 2rem auto;
}

@keyframes spin {
    0% { transform: rotate(0deg); }
    100% { transform: rotate(360deg); }
}
</style>
""", unsafe_allow_html=True)

# ===================== SESSION STATE =====================
if 'analysis_complete' not in st.session_state:
    st.session_state.analysis_complete = False
if 'analysis_results' not in st.session_state:
    st.session_state.analysis_results = None
if 'patient_info' not in st.session_state:
    st.session_state.patient_info = {}

# ===================== HEADER =====================
st.markdown("""
<div class="title-box fade-in">
    <h1>🫁 Thorax Tumor Detection System</h1>
    <p>AI-powered detection, segmentation, and comprehensive analysis</p>
</div>
""", unsafe_allow_html=True)

# ===================== FEATURE CARDS =====================
st.markdown('<div class="fade-in">', unsafe_allow_html=True)
c1, c2, c3 = st.columns(3)

with c1:
    st.markdown("""
    <div class="feature-card">
        <h3>🔬 AI-Based Detection</h3>
        <p>Advanced deep learning algorithms classify scans as benign, malignant, or normal with high accuracy.</p>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div class="feature-card">
        <h3>🎯 Tumor Localization</h3>
        <p>Precise segmentation highlights the exact tumor region for better visualization and analysis.</p>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown("""
    <div class="feature-card">
        <h3>📊 Quantitative Analysis</h3>
        <p>Extracts and analyzes tumor size, shape irregularity, and tissue intensity patterns.</p>
    </div>
    """, unsafe_allow_html=True)
st.markdown('</div>', unsafe_allow_html=True)

st.divider()

# ===================== PATIENT INFORMATION SECTION =====================
with st.expander("📝 Patient Information", expanded=not st.session_state.analysis_complete):
    st.markdown('<div class="patient-info-form">', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        patient_name = st.text_input("Full Name", placeholder="Enter patient name")
    with col2:
        patient_age = st.number_input("Age", min_value=0, max_value=120, value=45)
    with col3:
        patient_gender = st.selectbox("Gender", ["Female", "Male", "Other"])
    
    patient_notes = st.text_area("Additional Notes (Optional)", placeholder="Any relevant medical history or notes...")
    
    if st.button("Save Patient Information", use_container_width=True):
        st.session_state.patient_info = {
            'name': patient_name,
            'age': patient_age,
            'gender': patient_gender,
            'notes': patient_notes
        }
        st.success("✅ Patient information saved successfully!")
    
    st.markdown('</div>', unsafe_allow_html=True)

# ===================== UPLOAD SECTION =====================
st.markdown("""
<div class="upload-box fade-in">
    <div class="upload-title">📤 Upload Medical Image</div>
    <div class="upload-subtext">
        Drag and drop or click to upload (Supported: JPG, PNG, JPEG)
    </div>
</div>
""", unsafe_allow_html=True)

uploaded_file = st.file_uploader("", type=["jpg", "jpeg", "png"], label_visibility="collapsed")

# ===================== PROCESSING =====================
if uploaded_file is not None:
    if not st.session_state.patient_info:
        st.warning("⚠️ Please fill in patient information before analysis")
    else:
        image = Image.open(uploaded_file)
        image_np = np.array(image)

        if len(image_np.shape) == 3:
            gray = cv2.cvtColor(image_np, cv2.COLOR_BGR2GRAY)
        else:
            gray = image_np

        resized = cv2.resize(gray, (224, 224))
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(resized)

        st.markdown("## 🔍 Image Analysis")
        
        # Image visualization in professional layout
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("### Original Image")
            st.image(image, use_column_width=True)
        
        with col2:
            st.markdown("### Enhanced Image")
            st.image(enhanced, use_column_width=True)

        st.divider()

        # Classification with loading animation
        with st.spinner("🤖 AI is analyzing the image..."):
            input_img = enhanced / 255.0
            input_img = input_img.reshape(1, 224, 224, 1)

            prediction = model.predict(input_img)
            class_index = np.argmax(prediction)
            confidence = np.max(prediction) * 100

            tumor_type = classes[class_index]
            tumor_status = "Not Detected" if tumor_type == "Normal" else "Detected"
            risk = "Low" if tumor_type == "Normal" else ("High" if tumor_type == "Malignant" else "Medium")

        # Results Summary with professional styling
        st.markdown("## 📋 Analysis Results")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            if tumor_status == "Detected":
                st.markdown("""
                <div style="background: #ffebee; padding: 1.5rem; border-radius: 15px; text-align: center; border-left: 5px solid #f44336;">
                    <h4 style="color: #c62828; margin:0;">⚠️ Status</h4>
                    <h2 style="color: #c62828; margin:0.5rem 0;">Detected</h2>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div style="background: #e8f5e9; padding: 1.5rem; border-radius: 15px; text-align: center; border-left: 5px solid #4CAF50;">
                    <h4 style="color: #2e7d32; margin:0;">✅ Status</h4>
                    <h2 style="color: #2e7d32; margin:0.5rem 0;">Not Detected</h2>
                </div>
                """, unsafe_allow_html=True)
        
        with col2:
            if tumor_type == "Benign":
                bg_color = "#fff3e0"
                border_color = "#f57c00"
            elif tumor_type == "Malignant":
                bg_color = "#ffebee"
                border_color = "#c62828"
            else:
                bg_color = "#e8f5e9"
                border_color = "#2e7d32"
            
            st.markdown(f"""
            <div style="background: {bg_color}; padding: 1.5rem; border-radius: 15px; text-align: center; border-left: 5px solid {border_color};">
                <h4 style="color: {border_color}; margin:0;">Tumor Type</h4>
                <h2 style="color: {border_color}; margin:0.5rem 0;">{tumor_type}</h2>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            risk_colors = {
                "Low": ("#e8f5e9", "#2e7d32"),
                "Medium": ("#fff3e0", "#f57c00"),
                "High": ("#ffebee", "#c62828")
            }
            bg_color, text_color = risk_colors.get(risk, ("#ffffff", "#000000"))
            
            st.markdown(f"""
            <div style="background: {bg_color}; padding: 1.5rem; border-radius: 15px; text-align: center; border-left: 5px solid {text_color};">
                <h4 style="color: {text_color}; margin:0;">Risk Level</h4>
                <h2 style="color: {text_color}; margin:0.5rem 0;">{risk}</h2>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            confidence_color = "#4CAF50" if confidence > 70 else "#f57c00" if confidence > 40 else "#f44336"
            st.markdown(f"""
            <div style="background: #e3f2fd; padding: 1.5rem; border-radius: 15px; text-align: center; border-left: 5px solid {confidence_color};">
                <h4 style="color: {confidence_color}; margin:0;">Confidence</h4>
                <h2 style="color: {confidence_color}; margin:0.5rem 0;">{confidence:.1f}%</h2>
            </div>
            """, unsafe_allow_html=True)

        st.divider()

        # Store results for report
        st.session_state.analysis_results = {
            'tumor_status': tumor_status,
            'tumor_type': tumor_type,
            'risk_level': risk,
            'confidence': confidence,
            'measurements': {}
        }

        # Segmentation and Feature Analysis
        if tumor_status == "Detected":
            st.markdown("## 🎯 Tumor Localization & Analysis")
            
            with st.spinner("🔍 Performing segmentation..."):
                seg_input = cv2.resize(gray, (128, 128)) / 255.0
                seg_input = seg_input.reshape(1, 128, 128, 1)

                pred_mask = seg_model.predict(seg_input)[0, :, :, 0]
                pred_mask = (pred_mask > 0.5).astype(np.uint8) * 255

                mask_resized = cv2.resize(pred_mask, (gray.shape[1], gray.shape[0]))

                kernel = np.ones((5, 5), np.uint8)
                mask_clean = cv2.morphologyEx(mask_resized, cv2.MORPH_CLOSE, kernel)
                mask_clean = cv2.morphologyEx(mask_clean, cv2.MORPH_OPEN, kernel)

                features = extract_features(mask_clean, gray)
                contours, _ = cv2.findContours(mask_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                if contours:
                    largest_contour = max(contours, key=cv2.contourArea)
                    output = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                    cv2.drawContours(output, [largest_contour], -1, (255, 0, 0), 3)

                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown("### Segmented Region")
                        st.image(output, use_column_width=True)
                    
                    with col2:
                        if features:
                            area, perimeter, compactness, mean_intensity = features
                            
                            # Store measurements for report
                            st.session_state.analysis_results['measurements'] = {
                                'area': area,
                                'perimeter': perimeter,
                                'compactness': compactness,
                                'mean_intensity': mean_intensity
                            }
                            
                            st.markdown("### 📏 Quantitative Measurements")
                            
                            m1, m2 = st.columns(2)
                            with m1:
                                st.metric("Area", f"{area:.1f} px²")
                                st.metric("Perimeter", f"{perimeter:.1f} px")
                            with m2:
                                st.metric("Shape Irregularity", f"{compactness:.2f}")
                                st.metric("Mean Intensity", f"{mean_intensity:.1f}")

                else:
                    st.info("No tumor region could be segmented clearly.")
        else:
            st.success("✅ No tumor detected in the analyzed image.")

        st.divider()

        # Confidence Gauge
        st.markdown("## 📊 Confidence Analysis")
        
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=float(confidence),
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "AI Confidence Score", 'font': {'size': 20}},
            delta={'reference': 70, 'increasing': {'color': "#ff6b9d"}},
            gauge={
                'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#1e3a5f"},
                'bar': {'color': "#4facfe"},
                'bgcolor': "rgba(255,255,255,0.3)",
                'borderwidth': 2,
                'bordercolor': "rgba(79,172,254,0.3)",
                'steps': [
                    {'range': [0, 40], 'color': '#e8f5e9'},
                    {'range': [40, 70], 'color': '#fff3e0'},
                    {'range': [70, 100], 'color': '#ffebee'}
                ],
                'threshold': {
                    'line': {'color': "#ff6b9d", 'width': 4},
                    'thickness': 0.75,
                    'value': 70
                }
            }
        ))
        
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font={'color': "#1e3a5f", 'family': "Inter"},
            height=300,
            margin=dict(l=20, r=20, t=50, b=20)
        )
        
        st.plotly_chart(fig, use_container_width=True)

        st.divider()

        # ===================== REPORT GENERATION SECTION =====================
        st.markdown("## 📄 Generate Medical Report")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("""
            <div style="background: #f8faff; padding: 1.5rem; border-radius: 15px;">
                <h4 style="color: #1e3a5f; margin-bottom: 1rem;">Report Preview</h4>
                <p><strong>Patient:</strong> {}</p>
                <p><strong>Analysis Date:</strong> {}</p>
                <p><strong>Findings:</strong> {}</p>
                <p><strong>Confidence:</strong> {:.1f}%</p>
            </div>
            """.format(
                st.session_state.patient_info.get('name', 'Not specified'),
                datetime.now().strftime("%Y-%m-%d %H:%M"),
                tumor_status,
                confidence
            ), unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div style="background: linear-gradient(135deg, #1e3a5f, #2b5a8c); padding: 1.5rem; border-radius: 15px; color: white;">
                <h4 style="color: white; margin-bottom: 1rem;">📥 Download Options</h4>
            """, unsafe_allow_html=True)
            
            if st.button("📊 Generate HTML Report", use_container_width=True):
                # Generate HTML report
                html_report = generate_html_report(
                    st.session_state.patient_info.get('name', 'Not specified'),
                    st.session_state.patient_info.get('age', 'Not specified'),
                    st.session_state.patient_info.get('gender', 'Not specified'),
                    st.session_state.analysis_results
                )
                
                # Create download button
                st.download_button(
                    label="📥 Download Report",
                    data=html_report,
                    file_name=f"MediScan_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html",
                    mime="text/html",
                    use_container_width=True
                )
            
            if st.button("🔄 New Analysis", use_container_width=True):
                st.session_state.analysis_complete = False
                st.session_state.analysis_results = None
                st.rerun()
            
            st.markdown("</div>", unsafe_allow_html=True)

        # Disclaimer
        st.markdown("""
        <div style="background: #fff3e0; padding: 1rem; border-radius: 10px; margin-top: 2rem; border-left: 5px solid #ff9800;">
            <p style="margin:0; color: #e65100; font-size: 0.9rem;">
                <strong>⚠️ Medical Disclaimer:</strong> This analysis is generated by an AI system and should be reviewed 
                by a qualified healthcare professional. It is not a definitive medical diagnosis. Always consult with a 
                licensed physician for proper medical advice and treatment.
            </p>
        </div>
        """, unsafe_allow_html=True)

else:
    st.info("👆 Please upload an image to begin analysis")

# Footer
st.markdown("""
<div style="text-align: center; margin-top: 3rem; padding: 1rem; opacity: 0.7;">
    <p>© 2024 MediScan AI - Advanced Medical Imaging Solutions</p>
    <p style="font-size: 0.8rem;">For research and clinical decision support only</p>
</div>
""", unsafe_allow_html=True)
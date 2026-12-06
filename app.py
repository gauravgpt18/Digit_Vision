import streamlit as st
import numpy as np
import joblib
import cv2
from PIL import Image

# Page Configuration
st.set_page_config(
    page_title="DigitVision AI | Handwritten Digit Classifier",
    page_icon="🔢",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for Clean Dark Slate & Electric Cyan/Indigo UI
st.markdown("""
<style>
    /* Main Background */
    .stApp {
        background: linear-gradient(135deg, #0b1120 0%, #111827 50%, #0f172a 100%);
        color: #f8fafc;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Top Header Banner */
    .hero-box {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(56, 189, 248, 0.3);
        border-radius: 16px;
        padding: 1.5rem 2rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.4);
    }
    .hero-title {
        font-size: 2.1rem;
        font-weight: 800;
        background: linear-gradient(90deg, #38bdf8, #818cf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .hero-subtitle {
        color: #94a3b8;
        font-size: 0.98rem;
        margin-top: 0.35rem;
    }

    /* Section Headers */
    .section-header {
        font-size: 1.15rem;
        font-weight: 700;
        color: #e2e8f0;
        background: rgba(30, 41, 59, 0.75);
        border-left: 4px solid #38bdf8;
        padding: 0.75rem 1rem;
        border-radius: 8px;
        margin-bottom: 1rem;
    }

    /* Prediction Result Box */
    .result-box {
        background: linear-gradient(145deg, rgba(14, 165, 233, 0.16), rgba(99, 102, 241, 0.16));
        border: 2px solid #38bdf8;
        border-radius: 16px;
        padding: 1.8rem;
        text-align: center;
        box-shadow: 0 0 25px rgba(56, 189, 248, 0.25);
    }
    .result-label {
        font-size: 0.9rem;
        text-transform: uppercase;
        letter-spacing: 2px;
        color: #38bdf8;
        font-weight: 700;
    }
    .result-digit {
        font-size: 4.8rem;
        font-weight: 900;
        color: #ffffff;
        line-height: 1.1;
        margin: 0.4rem 0;
        text-shadow: 0 0 20px rgba(56, 189, 248, 0.65);
    }
    .confidence-badge {
        display: inline-block;
        background: rgba(16, 185, 129, 0.2);
        color: #34d399;
        border: 1px solid rgba(52, 211, 153, 0.45);
        padding: 0.3rem 0.9rem;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 600;
    }

    /* Primary Button */
    div.stButton > button:first-child {
        background: linear-gradient(90deg, #0284c7, #4f46e5);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.65rem 1.5rem;
        font-size: 1rem;
        font-weight: 600;
        width: 100%;
        margin-top: 0.5rem;
        transition: all 0.25s ease;
        box-shadow: 0 4px 15px rgba(2, 132, 199, 0.35);
    }
    div.stButton > button:first-child:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(79, 70, 229, 0.5);
    }

    /* File Uploader */
    [data-testid="stFileUploader"] {
        background-color: rgba(30, 41, 59, 0.5);
        border: 1px dashed #38bdf8;
        border-radius: 12px;
        padding: 0.8rem;
    }
</style>
""", unsafe_allow_html=True)

MODEL_PATH = "numpredict.pkl"

@st.cache_resource
def load_knn_model(path):
    data = joblib.load(path)
    if isinstance(data, dict) and "Model" in data:
        return data["Model"]
    return data

# Robust Preprocessing for Real Camera Photos (Handles gray/shadowed paper)
def smart_preprocess_digit(pil_img, invert_mode="Auto", thicken_strokes=True):
    # 1. Convert to Grayscale & resize large camera photos for consistent kernel behavior
    img_gray = np.array(pil_img.convert("L"))
    h, w = img_gray.shape
    max_dim = max(h, w)
    if max_dim > 400:
        scale = 400.0 / max_dim
        img_gray = cv2.resize(img_gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    # 2. Blur to remove paper grain/noise
    blurred = cv2.GaussianBlur(img_gray, (5, 5), 0)

    # 3. Otsu Thresholding (Separates ink from paper even on gray/shadowed background)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 4. Smart Background Check: Check border pixels (top, bottom, left, right edges)
    # Agar border zyada tar white (255) hai, toh iska matlab paper white/gray hai aur digit black -> Invert karo!
    border_pixels = np.concatenate([
        binary[0, :], binary[-1, :], binary[:, 0], binary[:, -1]
    ])
    is_light_bg = np.mean(border_pixels) > 127

    if invert_mode == "Auto":
        if is_light_bg:
            thresh = 255 - binary
        else:
            thresh = binary
    elif invert_mode == "Force Invert (Light Paper)":
        thresh = 255 - binary
    else:
        thresh = binary

    # 5. Clean tiny isolated noise dots using morphological opening
    clean_kernel = np.ones((2, 2), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, clean_kernel)

    # 6. Enhance thin pen strokes so they match MNIST thickness
    if thicken_strokes:
        th, tw = thresh.shape
        k_size = max(2, int(min(th, tw) * 0.03))
        dilate_kernel = np.ones((k_size, k_size), np.uint8)
        thresh = cv2.dilate(thresh, dilate_kernel, iterations=1)

    # 7. Find Bounding Box of the digit only
    coords = cv2.findNonZero(thresh)
    if coords is None:
        blank = np.zeros((28, 28), dtype=np.uint8)
        return blank, blank.flatten().reshape(1, -1)

    x, y, bw, bh = cv2.boundingRect(coords)
    cropped = thresh[y:y+bh, x:x+bw]

    # 8. Fit inside 20x20 box while preserving aspect ratio
    if bw > bh:
        new_w = 20
        new_h = max(1, int(round((bh * 20.0) / bw)))
    else:
        new_h = 20
        new_w = max(1, int(round((bw * 20.0) / bh)))

    resized_digit = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # 9. Place onto 28x28 black canvas
    canvas = np.zeros((28, 28), dtype=np.uint8)
    pad_top = (28 - new_h) // 2
    pad_left = (28 - new_w) // 2
    canvas[pad_top:pad_top + new_h, pad_left:pad_left + new_w] = resized_digit

    # 10. Center of Mass Alignment (Exact MNIST centering)
    M = cv2.moments(canvas)
    if M["m00"] > 0:
        cx = M["m10"] / M["m00"]
        cy = M["m01"] / M["m00"]
        shift_x = np.round(14.0 - cx).astype(int)
        shift_y = np.round(14.0 - cy).astype(int)
        shift_matrix = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        canvas = cv2.warpAffine(canvas, shift_matrix, (28, 28))

    flattened = canvas.flatten().reshape(1, -1)
    return canvas, flattened

# Hero Section
st.markdown("""
<div class="hero-box">
    <h1 class="hero-title">DigitVision AI</h1>
    <p class="hero-subtitle">Smart Auto-Centering Handwritten Digit Recognition powered by K-Nearest Neighbors (KNN)</p>
</div>
""", unsafe_allow_html=True)

# Load Model
try:
    model = load_knn_model(MODEL_PATH)
except FileNotFoundError:
    st.error(f"⚠️ `{MODEL_PATH}` nahi mili! Kripya apni `.pkl` file ko `app.py` wale same folder mein rakhein.")
    st.stop()
except Exception as e:
    st.error(f"Model load karne mein error aaya: {e}")
    st.stop()

# Main Layout
col1, col2 = st.columns([1.05, 1], gap="large")

with col1:
    st.markdown('<div class="section-header">1. Upload Digit Image</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Handwritten digit ki photo upload karein (0–9)",
        type=["png", "jpg", "jpeg"]
    )
    
    opt_c1, opt_c2 = st.columns([1.2, 1])
    with opt_c1:
        invert_mode = st.selectbox(
            "Background Mode",
            ["Auto", "Force Invert (Light Paper)", "No Invert (Dark Background)"]
        )
    with opt_c2:
        st.markdown("<br>", unsafe_allow_html=True)
        thicken_strokes = st.checkbox("Enhance pen thickness", value=True)

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Original Image", width=220)
        predict_clicked = st.button("Predict Digit")
    else:
        st.info("Prediction start karne ke liye upar ek digit image upload karein.")
        predict_clicked = False

with col2:
    st.markdown('<div class="section-header">2. Auto-Centered Model View & Result</div>', unsafe_allow_html=True)
    
    if uploaded_file is not None and predict_clicked:
        processed_28x28, features = smart_preprocess_digit(
            image, 
            invert_mode=invert_mode, 
            thicken_strokes=thicken_strokes
        )
        
        pred = model.predict(features)[0]
        probs = model.predict_proba(features)[0]
        confidence = np.max(probs) * 100

        sub_c1, sub_c2 = st.columns([1, 1.3])
        with sub_c1:
            st.image(processed_28x28, caption="Model Input (28×28)", width=150)
            st.caption("Black background + centered white digit (MNIST format)")
        with sub_c2:
            st.markdown(f"""
            <div class="result-box">
                <div class="result-label">Predicted Digit</div>
                <div class="result-digit">{pred}</div>
                <div class="confidence-badge">Confidence: {confidence:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>**Class Probability Distribution:**", unsafe_allow_html=True)
        classes = [str(c) for c in model.classes_]
        prob_dict = {cls: float(prob) for cls, prob in zip(classes, probs)}
        st.bar_chart(prob_dict, height=180, color="#38bdf8")

    elif uploaded_file is not None:
        st.write("Image upload ho gayi hai! Result dekhne ke liye **Predict Digit** button dabayein.")
    else:
        st.write("Yahan par tumhari image ka saaf `28×28` black-and-white version aur predicted digit dikhai dega.")
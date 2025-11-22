import streamlit as st
import cv2
import numpy as np
from PIL import Image

# --- 1. DEFINE OUR PROCESSING FUNCTIONS ---
# These are the exact functions from your notebook, cleaned up for the app.

def make_coordinates(image, line_parameters):
    if line_parameters is None:
        return None
    slope, intercept = line_parameters
    y1 = image.shape[0]
    y2 = int(y1 * 0.55) # Match your ROI height
    if slope == 0:
        return None
    x1 = int((y1 - intercept) / slope)
    x2 = int((y2 - intercept) / slope)
    return np.array([x1, y1, x2, y2])

def average_slope_intercept_robust(image, lines):
    left_fit = []
    right_fit = []
    image_width = image.shape[1]

    if lines is None:
        return None, None

    for line in lines:
        x1, y1, x2, y2 = line[0]
        if x1 == x2: continue
        
        parameters = np.polyfit((x1, x2), (y1, y2), 1)
        slope = parameters[0]
        intercept = parameters[1]

        if abs(slope) < 0.5: continue # Filter horizontal lines

        if slope < 0: # Left Candidate
            if x1 < image_width * 0.6 and x2 < image_width * 0.6:
                left_fit.append((slope, intercept))
        else: # Right Candidate
            if x1 > image_width * 0.4 and x2 > image_width * 0.4:
                right_fit.append((slope, intercept))

    left_fit_average = np.average(left_fit, axis=0) if left_fit else None
    right_fit_average = np.average(right_fit, axis=0) if right_fit else None

    left_line = make_coordinates(image, left_fit_average)
    right_line = make_coordinates(image, right_fit_average)
    return left_line, right_line

def process_image_pipeline(image_rgb):
    """
    Takes an RGB image, runs the lane detection pipeline, 
    and returns the final image with lines drawn.
    """
    # 1. Convert to BGR for OpenCV processing (since OpenCV likes BGR)
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    
    # 2. Color Masking (White & Yellow)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    lower_white = np.array([0, 0, 200]); upper_white = np.array([180, 40, 255])
    lower_yellow = np.array([20, 100, 100]); upper_yellow = np.array([35, 255, 255])
    mask_white = cv2.inRange(hsv, lower_white, upper_white)
    mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)
    combined_mask = cv2.bitwise_or(mask_white, mask_yellow)

    # 3. Edge Detection
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    canny = cv2.Canny(blur, 50, 150)
    
    # 4. Filter Edges by Color
    filtered_edges = cv2.bitwise_and(canny, combined_mask)

    # 5. ROI Masking
    height, width = image_bgr.shape[:2]
    # Using your "Wider" ROI vertices
    vertices = np.array([[
        (0, height),
        (int(width * 0.2), int(height * 0.55)),
        (int(width * 0.8), int(height * 0.55)),
        (width, height)
    ]], dtype=np.int32)
    roi_mask = np.zeros_like(filtered_edges)
    cv2.fillPoly(roi_mask, vertices, 255)
    roi_edges = cv2.bitwise_and(filtered_edges, roi_mask)

    # 6. Morphological Closing (Connect Dashes)
    kernel = np.ones((5, 5), np.uint8)
    dilated = cv2.dilate(roi_edges, kernel, iterations=2)
    eroded = cv2.erode(dilated, kernel, iterations=1)
    
    # 7. Hough Transform (Your tuned parameters)
    lines = cv2.HoughLinesP(eroded, 2, np.pi/180, 10, np.array([]), minLineLength=10, maxLineGap=50)

    # 8. Averaging & Drawing
    left_line, right_line = average_slope_intercept_robust(image_bgr, lines)
    
    line_image = np.zeros_like(image_bgr)
    if left_line is not None:
        x1, y1, x2, y2 = left_line
        cv2.line(line_image, (x1, y1), (x2, y2), (255, 0, 0), 10) # Blue (RGB for Streamlit)
    if right_line is not None:
        x1, y1, x2, y2 = right_line
        cv2.line(line_image, (x1, y1), (x2, y2), (0, 0, 255), 10) # Red (RGB for Streamlit)

    # Combine
    result_bgr = cv2.addWeighted(image_bgr, 0.8, line_image, 1, 0)
    
    # Convert back to RGB for display in Streamlit
    result_rgb = cv2.cvtColor(result_bgr, cv2.COLOR_BGR2RGB)
    
    return result_rgb, eroded

# --- 2. BUILD THE STREAMLIT APP ---

st.title("🛣️ Road Lane Detection App")
st.write("Upload a dashcam image to detect lane lines!")

# File Uploader
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Load the image
    image = Image.open(uploaded_file)
    image_np = np.array(image) # Convert PIL image to numpy array

    # Create two columns to show "Before" and "After" side-by-side
    col1, col2 = st.columns(2)

    with col1:
        st.header("Original Image")
        st.image(image, use_column_width=True)

    # Process the image when user uploads it
    with st.spinner('Detecting lanes...'):
        result_image, debug_edges = process_image_pipeline(image_np)

    with col2:
        st.header("Detected Lanes")
        st.image(result_image, use_column_width=True)
    
    # Optional: Show the intermediate edge detection view (Debug view)
    with st.expander("See Pipeline Logic (Debug View)"):
        st.write("This is what the computer sees after Edge Detection + ROI + Morphology:")
        st.image(debug_edges, caption="Processed Edges", use_column_width=True)
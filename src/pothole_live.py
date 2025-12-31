import cv2
import numpy as np
import tensorflow as tf

# ==========================================
# 1. MODEL INITIALIZATION
# ==========================================
# Load the optimized TFLite model
model_path = r"C:\Users\Aryan\Desktop\Pothole Detection System\models\best_float16.tflite"
interpreter = tf.lite.Interpreter(model_path=model_path)
interpreter.allocate_tensors()

# Get model input and output details
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Automatically fetch the image size the model expects (e.g., 640x640)
_, input_h, input_w, _ = input_details[0]['shape']

# ==========================================
# 2. CAMERA SETUP
# ==========================================
cap = cv2.VideoCapture(0)

print(f"--- Aryan's Pothole Detection System Active ---")
print(f"Model Input Size: {input_w}x{input_h}")
print("Press 'q' to exit the application.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Get original frame dimensions
    h, w, _ = frame.shape

    # PRE-PROCESSING: Resize image to model specs and normalize pixels to [0, 1]
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (input_w, input_h))
    input_data = np.expand_dims(img, axis=0).astype(np.float32) / 255.0

    # ==========================================
    # 3. AI INFERENCE (THE BRAIN)
    # ==========================================
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()
    
    # Extract raw output data (usually shape 1, 5, 8400)
    output = interpreter.get_tensor(output_details[0]['index']) 

    # ==========================================
    # 4. DATA DECODING & POST-PROCESSING
    # ==========================================
    # Transpose to get 8,400 rows of candidate detections
    output = output[0].transpose()
    
    boxes = []
    confidences = []

    for row in output:
        # row[4] contains the confidence score for the 'pothole' class
        conf = row[4] 

        if conf > 0.45: # Filter out weak detections
            # YOLOv8 coordinates: [center_x, center_y, width, height]
            cx, cy, box_w, box_h = row[:4]
            
            # Determine if coordinates are normalized [0-1] or pixel-based [0-640]
            mult_w, mult_h = (w, h) if cx <= 1.0 else (w/input_w, h/input_h)
            
            # Convert center-based coords to top-left corner (x1, y1)
            x1 = int((cx - box_w/2) * mult_w)
            y1 = int((cy - box_h/2) * mult_h)
            bw = int(box_w * mult_w)
            bh = int(box_h * mult_h)
            
            boxes.append([x1, y1, bw, bh])
            confidences.append(float(conf))

    # NON-MAXIMUM SUPPRESSION (NMS): Removes duplicate boxes over the same pothole
    indices = cv2.dnn.NMSBoxes(boxes, confidences, 0.4, 0.45)
    pothole_count = len(indices)

    # ==========================================
    # 5. USER INTERFACE & VISUALIZATION
    # ==========================================
    # DRAW THE DASHBOARD (Semi-transparent bar at top)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (350, 65), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    
    cv2.putText(frame, f"POTHOLES DETECTED: {pothole_count}", (20, 42), 
                cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 255, 0), 2)

    # DRAW DETECTIONS
    if pothole_count > 0:
        for i in indices.flatten():
            x, y, bw, bh = boxes[i]
            
            # Draw primary bounding box
            cv2.rectangle(frame, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
            
            # Draw background for text label
            label = f"Pothole {confidences[i]:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (x, y-22), (x+tw+5, y), (0, 255, 0), -1)
            
            # Draw text label (confidence score)
            cv2.putText(frame, label, (x+2, y-7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA)

    # Show the final window
    cv2.imshow('Aryan - Road Maintenance AI Deployment', frame)
    
    # Close application on 'q' key press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# CLEANUP
cap.release()
cv2.destroyAllWindows()
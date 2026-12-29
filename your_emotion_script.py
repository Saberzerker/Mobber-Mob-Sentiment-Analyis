import os

import matplotlib
matplotlib.use("Agg")  # Flask calls this off the main thread; GUI backends fail there
import matplotlib.pyplot as plt
import cv2
import numpy as np
import torch

from src.emotion_classifier import EMOTION_LABELS
from src.faces import FaceDetector, preprocess
from src.fer2013 import teacher_to_student
from src.teacher import EmotionViT

def analyze_group_emotion_with_deepface(image_path, model_path='model2.pth'):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = EmotionViT().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    value_map = {
        "angry":     0.0,
        "fearful":   2.0,
        "sad":       4.0,
        "neutral":   6.0,
        "surprised": 8.0,
        "happy":    10.0,
    }
    val_arr=[0.0,2.0,10.0,6.0,4.0,8.0]
    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        print("Could not read image.")
        return None, None, None
    image_for_draw = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    boxes = FaceDetector().detect(image_bgr)
    if not boxes:
        print("No faces detected.")
        return None, None, None

    emotions = []
    face_crops_by_emotion = {e: [] for e in EMOTION_LABELS}

    fig = plt.figure(figsize=(16, 8))
    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2)

    img_height, img_width = image_for_draw.shape[:2]
    scale_factor = max(img_height, img_width) / 1000.0
    font_scale = max(0.5, 0.8 * scale_factor)
    thickness = max(2, int(2 * scale_factor))
    val = []  # List to store weighted emotion values
    val2=[]
    for x, y, w, h in boxes:
        face_bgr = image_bgr[y:y + h, x:x + w]
        face_tensor = torch.from_numpy(preprocess(face_bgr)).unsqueeze(0).to(device)

        with torch.no_grad():
            logits, _ = model(face_tensor)
            probs = torch.softmax(teacher_to_student(logits), dim=1).cpu().numpy()[0]
            a=torch.dot(torch.tensor(probs),torch.tensor(val_arr))
            print(probs)
            emotion_idx = np.argmax(probs)
            emotion = EMOTION_LABELS[emotion_idx]
            confidence = probs[emotion_idx]
            val.append(a)  # Weighted value
            val2.append(value_map[emotion])
            emotions.append(emotion)

        # Draw box and emotion label
        cv2.rectangle(image_for_draw, (x, y), (x + w, y + h), (0, 255, 0), thickness)
        cv2.putText(image_for_draw, f"{emotion}",
                    (x, max(0, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 0), thickness)

        # Store cropped face for emotion group display
        resized_crop = cv2.resize(cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB), (100, 100))
        face_crops_by_emotion[emotion].append(resized_crop)

    # Calculate overall mob score
    if val:
        mob_score = sum(val) / len(val)  # Average of weighted values
        print(f"Overall Mob Score: {mob_score:.2f}")
    else:
        mob_score = None
        print("No mob score could be calculated (no faces detected).")

    # Show image with annotations
    ax1.imshow(image_for_draw)
    ax1.axis('off')
    ax1.set_title("Detected Faces with Emotions")

    # Emotion bar chart
    unique, counts = np.unique(emotions, return_counts=True)
    emotion_counts = {e: 0 for e in EMOTION_LABELS}
    for emotion, count in zip(unique, counts):
        emotion_counts[emotion] = count

    ax2.bar(EMOTION_LABELS, [emotion_counts[e] for e in EMOTION_LABELS], color='skyblue')
    ax2.set_title("Emotion Distribution")
    ax2.set_xlabel("Emotion")
    ax2.set_ylabel("Count")
    ax2.tick_params(axis='x', rotation=45)

    plt.tight_layout()
    fig.canvas.draw()  # 🔥 Add this line before saving
    os.makedirs("static/uploads", exist_ok=True)
    plt.savefig("static/uploads/output.png")
    plt.close(fig)

    # Show cropped faces by emotion
    fig_crop, axs = plt.subplots(len(EMOTION_LABELS), 1, figsize=(10, len(EMOTION_LABELS) * 2))
    if len(EMOTION_LABELS) == 1:
        axs = [axs]  # If only one row

    for idx, emotion in enumerate(EMOTION_LABELS):
        faces = face_crops_by_emotion[emotion]
        if not faces:
            axs[idx].axis('off')
            axs[idx].set_title(f"{emotion} (0)")
            continue

        collage = np.hstack(faces)
        axs[idx].imshow(collage)
        axs[idx].axis('off')
        axs[idx].set_title(f"{emotion} ({len(faces)})")

    plt.tight_layout()
    plt.savefig("static/uploads/grouped_faces.png")
    plt.close(fig_crop)
    print(val)
    mob_score = sum(val) / len(val)  # Average of weighted values
    avg_val2 = sum(val2) / len(val2) if val2 else 0  # Average of val2
    print(f"Overall Mob Score (val): {mob_score:.2f}")
    print(f"Overall Mob Score (val2): {avg_val2:.2f}")

    # Create gradient bars
    fig, ax = plt.subplots(2, 1, figsize=(8, 2))
    gradient = np.linspace(0, 1, 256).reshape(1, -1)
    gradient = np.vstack((gradient, gradient))

    # Determine the most frequently occurring emotion
    max_emotion = max(emotion_counts, key=emotion_counts.get)

    # Gradient bar for val
    ax[0].imshow(gradient, aspect='auto', cmap='RdYlGn', extent=[0, 10, 0, 1])
    ax[0].set_title(f"Mob Score (val): {mob_score:.2f}\nMost Frequent Emotion: {max_emotion}")
    ax[0].set_xlim(0, 10)
    ax[0].set_xticks(range(0, 11))
    ax[0].set_yticks([])

    # Add pointer to the bar for val
    ax[0].plot([mob_score, mob_score], [0, 1], color='black', linestyle='--', linewidth=1.5)
    ax[0].text(mob_score, 1.1, f'{mob_score:.2f}', ha='center', va='bottom', fontsize=8, color='black')

    # Gradient bar for val2
    ax[1].imshow(gradient, aspect='auto', cmap='RdYlGn', extent=[0, 10, 0, 1])
    ax[1].set_title(f"Mob Score (val2): {avg_val2:.2f}")
    ax[1].set_xlim(0, 10)
    ax[1].set_xticks(range(0, 11))
    ax[1].set_yticks([])

    # Add pointer to the bar for val2
    ax[1].plot([avg_val2, avg_val2], [0, 1], color='black', linestyle='--', linewidth=1.5)
    ax[1].text(avg_val2, 1.1, f'{avg_val2:.2f}', ha='center', va='bottom', fontsize=8, color='black')

    plt.tight_layout()
    plt.savefig("static/uploads/gradient_bars.png")
    plt.close(fig)
    print("Gradient bars saved as static/uploads/gradient_bars.png")

    return "/static/uploads/output.png", "/static/uploads/grouped_faces.png", "/static/uploads/gradient_bars.png"
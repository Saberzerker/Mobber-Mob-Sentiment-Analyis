from PIL import Image
from deepface import DeepFace
import matplotlib.pyplot as plt
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from transformers import ViTModel

class EmotionViT(nn.Module):
    def __init__(self, num_emotions=7):
        super().__init__()
        self.vit = ViTModel.from_pretrained("google/vit-base-patch16-224")
        self.classifier = nn.Linear(768, num_emotions)

    def forward(self, x):
        outputs = self.vit(x)
        cls_token = outputs.last_hidden_state[:, 0]
        return self.classifier(cls_token), None

def analyze_group_emotion_with_deepface(image_path, model_path='model2.pth'):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = EmotionViT().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    emotion_labels = ["angry", "fearful", "happy", "neutral", "sad", "surprised"]
    value_map = {
        "angry":     0.0,
        "fearful":   2.0,
        "sad":       4.0,
        "neutral":   6.0,
        "surprised": 8.0,
        "happy":    10.0,
    }
    val_arr=[0.0,2.0,10.0,6.0,4.0,8.0]
    original_image = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB)
    image_for_draw = original_image.copy()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    faces = DeepFace.extract_faces(
        img_path=image_path,
        detector_backend='retinaface',
        enforce_detection=False,
        align=False
    )

    if not faces:
        print("No faces detected.")
        return

    emotions = []
    face_crops_by_emotion = {e: [] for e in emotion_labels}

    fig = plt.figure(figsize=(16, 8))
    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2)

    img_height, img_width = image_for_draw.shape[:2]
    scale_factor = max(img_height, img_width) / 1000.0
    font_scale = max(0.5, 0.8 * scale_factor)
    thickness = max(2, int(2 * scale_factor))
    val = []  # List to store weighted emotion values
    val2=[]
    for i, face in enumerate(faces):
        face_area = face["facial_area"]
        x, y, w, h = face_area['x'], face_area['y'], face_area['w'], face_area['h']

        face_img = face["face"]
        face_img = (face_img * 255).astype(np.uint8)
        face_pil = Image.fromarray(face_img)
        face_tensor = transform(face_pil).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = model(face_tensor)
            probs = torch.softmax(outputs[0], dim=1).cpu().numpy()[0]
            a=torch.dot(torch.tensor(probs[:6]),torch.tensor(val_arr))
            print(probs)
            emotion_idx = np.argmax(probs)
            emotion = emotion_labels[emotion_idx]
            confidence = probs[emotion_idx]
            val.append(a)  # Weighted value
            val2.append(value_map[emotion])
            emotions.append(emotion)

        # Draw box and emotion label
        cv2.rectangle(image_for_draw, (x, y), (x + w, y + h), (0, 255, 0), thickness)
        cv2.putText(image_for_draw, f"{emotion}",
                    (x, max(0, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 0), thickness)

        # Store cropped face for emotion group display
        resized_crop = cv2.resize(face_img, (100, 100))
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
    emotion_counts = {e: 0 for e in emotion_labels}
    for emotion, count in zip(unique, counts):
        emotion_counts[emotion] = count

    ax2.bar(emotion_labels, [emotion_counts[e] for e in emotion_labels], color='skyblue')
    ax2.set_title("Emotion Distribution")
    ax2.set_xlabel("Emotion")
    ax2.set_ylabel("Count")
    ax2.tick_params(axis='x', rotation=45)

    plt.tight_layout()
    fig.canvas.draw()  # 🔥 Add this line before saving
    plt.savefig("static/uploads/output.png")
    plt.close(fig)

    # Show cropped faces by emotion
    fig_crop, axs = plt.subplots(len(emotion_labels), 1, figsize=(10, len(emotion_labels) * 2))
    if len(emotion_labels) == 1:
        axs = [axs]  # If only one row

    for idx, emotion in enumerate(emotion_labels):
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
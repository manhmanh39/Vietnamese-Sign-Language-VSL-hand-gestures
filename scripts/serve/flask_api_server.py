from flask import Flask, request, jsonify, send_file
import torch
import numpy as np
import tempfile
import os
from pathlib import Path
from scripts.training.train_sign_recognition_model import TransferVSLClassifier, sample_video_frames

# Initialize Flask app
app = Flask(__name__)

# Load vector gallery
VECTOR_GALLERY_PATH = Path("VSL_Dataset/checkpoints_metric/vsl_vector_gallery_12k.pt")
vector_gallery = torch.load(VECTOR_GALLERY_PATH, map_location="cpu")

# Load model
CHECKPOINT_PATH = Path("VSL_Dataset/checkpoints/sign_model_best.pt")
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu")
num_classes = ckpt["num_classes"]
hidden_dim = ckpt["hidden_dim"]
backbone = ckpt.get("backbone", "resnet50")
model = TransferVSLClassifier(num_classes=num_classes, hidden_dim=hidden_dim, backbone=backbone)
model.load_state_dict(ckpt["model_state_dict"])
model.to(device).eval()

# Normalize parameters
mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

# Cosine similarity function
def cosine_similarity(vec1, vec2):
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

# Search vector gallery
def search_vector_gallery(embedding, top_k=5):
    similarities = []
    for idx, gallery_vec in enumerate(vector_gallery['vectors']):
        sim = cosine_similarity(embedding, gallery_vec)
        similarities.append((sim, vector_gallery['metadata'][idx]))
    similarities = sorted(similarities, key=lambda x: x[0], reverse=True)
    return similarities[:top_k]

# Extract embedding from video
def extract_embedding(video_bytes):
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp.write(video_bytes)
        tmp_path = tmp.name

    try:
        frames = sample_video_frames(tmp_path, num_frames=16, frame_size=224, is_train=False)
        if frames is None or len(frames) == 0:
            return None
        frames_norm = (frames.astype(np.float32) / 255.0 - mean) / std
        tensor = torch.tensor(frames_norm, dtype=torch.float32).permute(0, 3, 1, 2).unsqueeze(0).to(device)
        with torch.no_grad():
            embedding = model.extract_features(tensor).cpu().numpy().flatten()
        return embedding
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

# Endpoint: Recognize vocabulary from video
@app.route('/recognize', methods=['POST'])
def recognize():
    if 'video' not in request.files:
        return jsonify({"error": "No video file provided"}), 400

    video_file = request.files['video']
    video_bytes = video_file.read()

    embedding = extract_embedding(video_bytes)
    if embedding is None:
        return jsonify({"error": "Failed to process video"}), 400

    top_matches = search_vector_gallery(embedding)
    return jsonify({"matches": top_matches})

# Endpoint: Playback video from vocabulary
@app.route('/playback', methods=['GET'])
def playback():
    word = request.args.get('word')
    if not word:
        return jsonify({"error": "No word provided"}), 400

    for meta in vector_gallery['metadata']:
        if meta['word'] == word:
            video_path = meta['video_path']
            return send_file(video_path, as_attachment=True)

    return jsonify({"error": "Word not found in gallery"}), 404

# Run the Flask app
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
import os
import sys
import json
import subprocess
import cv2
import mediapipe as mp
import requests

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
VIDEO_URL = os.environ.get("VIDEO_URL")

def run_cmd(cmd):
    subprocess.run(cmd, shell=True, check=True)

# 1. Bersihkan URL & Download Video (Bypass Anti-Bot via TV Embedded Client)
print("--> Membersihkan URL dan mengunduh video...")
clean_url = VIDEO_URL.split("?")[0].split("&")[0]

download_cmd = (
    f'yt-dlp '
    f'--extractor-args "youtube:player_client=tv_embedded,web_embedded" '
    f'--no-check-certificates '
    f'-f "ba/b" -x --audio-format mp3 -o "audio.mp3" "{clean_url}" && '
    f'yt-dlp '
    f'--extractor-args "youtube:player_client=tv_embedded,web_embedded" '
    f'--no-check-certificates '
    f'-f "bv*[height<=1080]+ba/b[height<=1080]/best" --merge-output-format mp4 -o "source.mp4" "{clean_url}"'
)
run_cmd(download_cmd)

# 2. Transkripsi dengan Groq Whisper (Word-Level Timestamps)
print("--> Melakukan transkripsi audio...")
with open("audio.mp3", "rb") as f:
    res = requests.post(
        "https://api.groq.com/openai/v1/audio/transcriptions",
        headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
        files={"file": ("audio.mp3", f, "audio/mp3")},
        data={"model": "whisper-large-v3", "response_format": "verbose_json", "timestamp_granularities[]": "word"}
    )
transcript_data = res.json()

# 3. Analisis Hook Terbaik Menggunakan Gemini Flash
print("--> Menganalisis highlight video dengan AI...")
prompt = f"""
Berikut data transkrip video dengan timestamp:
{json.dumps(transcript_data.get('words', transcript_data.get('segments', [])))}

Pilih SATU segmen paling menarik/hook terbaik dengan durasi antara 30 sampai 50 detik.
Kembalikan HANYA format JSON valid tanpa markdown/teks tambahan:
{{"start": <float_detik_mulai>, "end": <float_detik_selesai>}}
"""

gemini_res = requests.post(
    f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={GEMINI_API_KEY}",
    json={"contents": [{"parts": [{"text": prompt}]}]}
)
gemini_text = gemini_res.json()["candidates"][0]["content"]["parts"][0]["text"].strip().replace("```json", "").replace("```", "")
clip_meta = json.loads(gemini_text)
start_sec, end_sec = clip_meta["start"], clip_meta["end"]

# 4. Potong Klip Sesuai Durasi Hook
print(f"--> Memotong klip: {start_sec}s - {end_sec}s")
run_cmd(f'ffmpeg -ss {start_sec} -to {end_sec} -i source.mp4 -c copy clip.mp4 -y')

# 5. Deteksi Koordinat Wajah (Auto-Crop Sumbu X)
print("--> Mendeteksi posisi wajah...")
cap = cv2.VideoCapture("clip.mp4")
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
target_w = int(height * (9 / 16))

mp_face = mp.solutions.face_detection.FaceDetection(min_detection_confidence=0.5)
x_centers, f_idx = [], 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break
    f_idx += 1
    if f_idx % 10 != 0: continue
    
    rgb = cv2.cvtColor(cv2.resize(frame, (640, 360)), cv2.COLOR_BGR2RGB)
    out = mp_face.process(rgb)
    if out.detections:
        for d in out.detections:
            box = d.location_data.relative_bounding_box
            x_centers.append((box.xmin + box.width / 2) * width)
            break
cap.release()

avg_x = sum(x_centers) / len(x_centers) if x_centers else width / 2
crop_x = int(max(0, min(avg_x - (target_w / 2), width - target_w)))

# 6. Generate Subtitle Dinamis (.ass) - Format Highlight Kuning
print("--> Membentuk subtitle dinamis...")
words = [w for w in transcript_data.get("words", []) if start_sec <= w["start"] <= end_sec]

def to_ass_time(s):
    rel_s = max(0, s - start_sec)
    h = int(rel_s // 3600)
    m = int((rel_s % 3600) // 60)
    sec = rel_s % 60
    return f"{h}:{m:02d}:{sec:05.2f}"

ass_header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {target_w}
PlayResY: {height}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial Black,48,&H00FFFFFF,&H0000FFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,5,0,2,20,20,180,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
events = []
for w in words:
    st = to_ass_time(w["start"])
    et = to_ass_time(w["end"])
    word_text = w["word"].upper()
    # Teks warna putih dengan border hitam tebal
    events.append(f"Dialogue: 0,{st},{et},Default,,0,0,0,,{{\\c&H0000FFFF\\b1}}{word_text}")

with open("subtitles.ass", "w", encoding="utf-8") as f:
    f.write(ass_header + "\n".join(events))

# 7. Render Video Final 9:16 + Subtitle
print("--> Merender output akhir...")
run_cmd(f'ffmpeg -i clip.mp4 -vf "crop={target_w}:{height}:{crop_x}:0,ass=subtitles.ass" -c:v libx264 -preset fast -c:a aac -b:a 192k output_short.mp4 -y')
print("SELESAI: output_short.mp4 berhasil dibuat.")

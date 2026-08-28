import os
import sys
import json
import subprocess
import cv2
import requests
import gdown
import re

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
RAW_GDRIVE_INPUT = os.environ.get("GDRIVE_FILE_ID", "")

def run_cmd(cmd):
    subprocess.run(cmd, shell=True, check=True)

# ==========================================
# 1. BERSIHKAN ID & UNDUH DARI GOOGLE DRIVE
# ==========================================
print("--> Memproses input Google Drive...")
clean_input = RAW_GDRIVE_INPUT.replace("=", "").strip()
file_id = clean_input

if "drive.google.com" in clean_input:
    match_d = re.search(r'/d/([a-zA-Z0-9_-]+)', clean_input)
    match_id = re.search(r'id=([a-zA-Z0-9_-]+)', clean_input)
    if match_d:
        file_id = match_d.group(1)
    elif match_id:
        file_id = match_id.group(1)

print(f"--> File ID yang akan diunduh: {file_id}")
download_url = f"https://drive.google.com/uc?id={file_id}"

print("--> Mengunduh video dari Google Drive...")
gdown.download(download_url, "source.mp4", quiet=False)

if not os.path.exists("source.mp4"):
    print("ERROR: Video gagal diunduh. Pastikan link Google Drive sudah berstatus public (Anyone with the link).")
    sys.exit(1)

# ==========================================
# 2. EKSTRAKSI AUDIO & TRANSKRIPSI (GROQ)
# ==========================================
print("--> Mengekstrak audio...")
run_cmd('ffmpeg -i source.mp4 -vn -ar 16000 -ac 1 -ab 64k audio.mp3 -y')

print("--> Transkripsi via Groq API...")
with open("audio.mp3", "rb") as f:
    res = requests.post(
        "https://api.groq.com/openai/v1/audio/transcriptions",
        headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
        files={"file": ("audio.mp3", f, "audio/mp3")},
        data={"model": "whisper-large-v3", "response_format": "verbose_json", "timestamp_granularities[]": "word"}
    )
transcript_data = res.json()

# ==========================================
# 3. MENGATUR HOOK & POTONGAN VIDEO
# ==========================================
print("--> Menganalisis durasi dan highlight...")
words_data = transcript_data.get('words', transcript_data.get('segments', []))

max_audio_duration = 35.0
if words_data:
    max_audio_duration = float(words_data[-1].get('end', 35.0))

start_sec = 0.0
end_sec = max_audio_duration

if max_audio_duration <= 60.0:
    print(f"--> Video sudah berdurasi pendek ({max_audio_duration:.1f}s), memproses full durasi.")
else:
    try:
        prompt = f"""
Berikut transkrip video ber-timestamp:
{json.dumps(words_data[:300])}

Pilih SATU segmen paling menarik/hook terbaik berdurasi antara 30 sampai 50 detik.
Format response WAJIB HANYA JSON: {{"start": <float_detik_mulai>, "end": <float_detik_selesai>}}
"""
        gemini_res = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={GEMINI_API_KEY}",
            headers={"Content-Type": "application/json"},
            json={"contents": [{"parts": [{"text": prompt}]}]}
        )
        res_json = gemini_res.json()
        if "candidates" in res_json:
            clean_json_str = res_json["candidates"][0]["content"]["parts"][0]["text"].strip().replace("```json", "").replace("```", "")
            clip_meta = json.loads(clean_json_str)
            start_sec = float(clip_meta["start"])
            end_sec = float(clip_meta["end"])
            print(f"--> Hook dari Gemini: {start_sec}s - {end_sec}s")
        else:
            print("--> Menggunakan durasi default 0 - 50 detik.")
            end_sec = min(50.0, max_audio_duration)
    except Exception as err:
        print(f"--> Analisis AI fallback: {err}")
        end_sec = min(50.0, max_audio_duration)

# ==========================================
# 4. POTONG KLIP VIDEO
# ==========================================
print(f"--> Memotong klip: {start_sec}s - {end_sec}s")
run_cmd(f'ffmpeg -ss {start_sec} -to {end_sec} -i source.mp4 -c copy clip.mp4 -y')

# ==========================================
# 5. SMART FACE TRACKING (OPENCV BUILT-IN)
# ==========================================
print("--> Menghitung koordinat posisi wajah untuk portrait 9:16...")
cap = cv2.VideoCapture("clip.mp4")
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
target_w = int(height * (9 / 16))

# Menggunakan model face detection bawaan OpenCV
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
x_centers, f_idx = [], 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: 
        break
    f_idx += 1
    if f_idx % 10 != 0: 
        continue
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50))
    if len(faces) > 0:
        # Ambil wajah dengan ukuran terbesar
        largest_face = max(faces, key=lambda item: item[2] * item[3])
        fx, fy, fw, fh = largest_face
        x_centers.append(fx + fw / 2)

cap.release()

avg_x = sum(x_centers) / len(x_centers) if x_centers else width / 2
crop_x = int(max(0, min(avg_x - (target_w / 2), width - target_w)))
print(f"--> Titik fokus crop X: {crop_x}")

# ==========================================
# 6. BUAT SUBTITLE DINAMIS (.ASS)
# ==========================================
print("--> Membentuk file subtitle (.ass)...")
words = [w for w in transcript_data.get("words", []) if start_sec <= w.get("start", 0) <= end_sec]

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
    events.append(f"Dialogue: 0,{st},{et},Default,,0,0,0,,{{\\c&H0000FFFF\\b1}}{w.get('word', '').upper()}")

with open("subtitles.ass", "w", encoding="utf-8") as f:
    f.write(ass_header + "\n".join(events))

# ==========================================
# 7. RENDER OUTPUT 9:16 + SUBTITLE
# ==========================================
print("--> Merender output video final 9:16...")
run_cmd(f'ffmpeg -i clip.mp4 -vf "crop={target_w}:{height}:{crop_x}:0,ass=subtitles.ass" -c:v libx264 -preset fast -c:a aac -b:a 192k output_short.mp4 -y')
print("✅ SELESAI: output_short.mp4 berhasil dibuat.")

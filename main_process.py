import os
import sys
import json
import subprocess
import cv2
import mediapipe as mp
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

# Hapus karakter = atau spasi yang bocor dari payload n8n
clean_input = RAW_GDRIVE_INPUT.replace("=", "").strip()
file_id = clean_input

# Deteksi otomatis jika user mengirim berupa link utuh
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
    print("ERROR: Video gagal diunduh. Pastikan link Google Drive sudah diset 'Anyone with the link' (Siapa saja yang memiliki link).")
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
# 3. MENCARI HOOK TERBAIK (DENGAN AUTO FALLBACK)
# ==========================================
print("--> Menganalisis highlight video via Gemini...")
words_data = transcript_data.get('words', transcript_data.get('segments', []))

# Ambil durasi akhir dari transkrip
max_audio_duration = 35.0
if words_data:
    max_audio_duration = words_data[-1].get('end', 35.0)

start_sec = 0.0
end_sec = max_audio_duration

# Jika video aslinya sudah pendek (<= 60 detik), langsung pakai seluruh video
if max_audio_duration <= 60.0:
    print(f"--> Video sudah berdurasi pendek ({max_audio_duration:.1f}s), menggunakan full durasi.")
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
            print(f"--> Hook terpilih dari Gemini: {start_sec}s - {end_sec}s")
        else:
            print(f"Peringatan Gemini API: {res_json}. Menggunakan potongan default 0 - 50 detik.")
            end_sec = min(50.0, max_audio_duration)
    except Exception as err:
        print(f"Peringatan saat analisis AI: {err}. Menggunakan durasi default.")
        end_sec = min(50.0, max_audio_duration)
)
# Membersihkan format markdown bawaan AI
clean_json_str = gemini_res.json()["candidates"][0]["content"]["parts"][0]["text"].strip().replace("```json", "").replace("```", "")
clip_meta = json.loads(clean_json_str)
start_sec, end_sec = clip_meta["start"], clip_meta["end"]

# ==========================================
# 4. POTONG KLIP VIDEO
# ==========================================
print(f"--> Memotong video: detik {start_sec} sampai {end_sec}...")
run_cmd(f'ffmpeg -ss {start_sec} -to {end_sec} -i source.mp4 -c copy clip.mp4 -y')

# ==========================================
# 5. SMART FACE TRACKING (MEDIAPIPE)
# ==========================================
print("--> Menghitung koordinat posisi wajah untuk potrait 9:16...")
cap = cv2.VideoCapture("clip.mp4")
width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
target_w = int(height * (9 / 16))

mp_face = mp.solutions.face_detection.FaceDetection(min_detection_confidence=0.5)
x_centers, f_idx = [], 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break
    f_idx += 1
    if f_idx % 10 != 0: continue # Ambil sampel tiap 10 frame agar proses cepat
    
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

# ==========================================
# 6. BUAT SUBTITLE DINAMIS (.ASS)
# ==========================================
print("--> Membuat file subtitle dinamis (.ass)...")
words = [w for w in transcript_data.get("words", []) if start_sec <= w["start"] <= end_sec]

def to_ass_time(s):
    rel_s = max(0, s - start_sec)
    h, m, sec = int(rel_s // 3600), int((rel_s % 3600) // 60), rel_s % 60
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
    st, et = to_ass_time(w["start"]), to_ass_time(w["end"])
    events.append(f"Dialogue: 0,{st},{et},Default,,0,0,0,,{{\\c&H0000FFFF\\b1}}{w.get('word', '').upper()}")

with open("subtitles.ass", "w", encoding="utf-8") as f:
    f.write(ass_header + "\n".join(events))

# ==========================================
# 7. RENDER FINAL
# ==========================================
print("--> Merender video final (Crop 9:16 + Subtitle)...")
run_cmd(f'ffmpeg -i clip.mp4 -vf "crop={target_w}:{height}:{crop_x}:0,ass=subtitles.ass" -c:v libx264 -preset fast -c:a aac -b:a 192k output_short.mp4 -y')
print("✅ SELESAI: output_short.mp4 berhasil dibuat.")

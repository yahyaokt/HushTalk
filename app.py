import os
import whisper
from moviepy import VideoFileClip, concatenate_videoclips
from flask import Flask, request, render_template, redirect, url_for, flash
import datetime
import warnings
import re
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
import cv2
import tempfile

app = Flask(__name__)
app.secret_key = "kunci_rahasia_untuk_proyek_sibi"

factory = StemmerFactory()
stemmer = factory.create_stemmer()

FOLDER_KATA = "statics/KATA"
FOLDER_HURUF = "statics/ABJAD"

UPLOAD_FOLDER = 'uploads'
OUTPUT_FOLDER = 'statics/videos'
TEMP_FOLDER = 'temp_videos'

for folder in [UPLOAD_FOLDER, OUTPUT_FOLDER, FOLDER_KATA, FOLDER_HURUF, TEMP_FOLDER]:
    if not os.path.exists(folder):
        os.makedirs(folder)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['OUTPUT_FOLDER'] = OUTPUT_FOLDER

TARGET_WIDTH = 640
TARGET_HEIGHT = 480
TARGET_FPS = 30

def resize_video_with_opencv(input_path, output_path, target_width=TARGET_WIDTH, target_height=TARGET_HEIGHT, target_fps=TARGET_FPS):
    try:
        cap = cv2.VideoCapture(input_path)
        
        if not cap.isOpened():
            print(f"Error: Tidak dapat membuka video {input_path}")
            return False
        
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        original_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        original_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"  Original: {original_width}x{original_height} @ {original_fps}fps, {total_frames} frames")
        print(f"  Target: {target_width}x{target_height} @ {target_fps}fps")
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, target_fps, (target_width, target_height))
        
        if not out.isOpened():
            print(f"Error: Tidak dapat membuat video output {output_path}")
            cap.release()
            return False
        
        frame_count = 0
        frame_interval = max(1, int(original_fps / target_fps)) if original_fps > target_fps else 1
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_count % frame_interval == 0:
                resized_frame = cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_LANCZOS4)
                out.write(resized_frame)
            
            frame_count += 1

        cap.release()
        out.release()
        
        print(f"  ✅ Video berhasil diresize: {output_path}")
        return True
        
    except Exception as e:
        print(f"  ❌ Error saat resize video: {e}")
        return False

def get_resized_video_clip(original_path, word_or_letter):
    """
    Mendapatkan video clip yang sudah diresize, atau melakukan resize jika belum ada.
    """
    # Buat nama file untuk video yang sudah diresize
    base_name = os.path.splitext(os.path.basename(original_path))[0]
    resized_filename = f"{word_or_letter}_{base_name}_resized.mp4"
    resized_path = os.path.join(TEMP_FOLDER, resized_filename)
    
    # Jika video yang sudah diresize belum ada, buat dulu
    if not os.path.exists(resized_path):
        print(f"  📐 Melakukan resize untuk: {word_or_letter}")
        success = resize_video_with_opencv(original_path, resized_path)
        if not success:
            print(f"  ⚠️  Gagal resize, menggunakan video asli untuk: {word_or_letter}")
            return VideoFileClip(original_path)
    
    # Load video yang sudah diresize
    return VideoFileClip(resized_path)

# ==============================================================================
# --- FUNGSI PRA-PEMROSESAN TEKS ---
# ==============================================================================
def preprocess_text(text):
    """Membersihkan dan melakukan stemming pada teks input."""
    print(f"Teks asli: '{text}'")
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    stemmed_text = stemmer.stem(text)
    print(f"Teks setelah stemming: '{stemmed_text}'")
    return stemmed_text

# ==============================================================================
# --- FUNGSI PEMBUATAN VIDEO ---
# ==============================================================================
def create_sign_language_video(text_input, output_filename):
    """
    Membuat video bahasa isyarat dari teks yang sudah di-stem dengan menggabungkan klip yang sudah diresize.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)

        processed_text = preprocess_text(text_input)
        words = processed_text.split()
        
        video_clips = []
        
        print(f"Memproses kata-kata: {words}")
        print(f"Target ukuran video: {TARGET_WIDTH}x{TARGET_HEIGHT} @ {TARGET_FPS}fps")
        
        for word in words:
            word_folder_path = os.path.join(FOLDER_KATA, word)
            
            if os.path.isdir(word_folder_path):
                try:
                    video_files = [f for f in os.listdir(word_folder_path) if f.endswith(('.mp4', '.mov', '.avi'))]
                    if video_files:
                        file_path = os.path.join(word_folder_path, video_files[0])
                        print(f"✅ Kata '{word}' ditemukan di '{file_path}'.")
                        
                        # Gunakan video yang sudah diresize
                        resized_clip = get_resized_video_clip(file_path, word)
                        video_clips.append(resized_clip)
                        continue
                except Exception as e:
                     print(f"Error saat memuat video untuk kata '{word}', akan dieja. Error: {e}")
            
            # Jika kata tidak ditemukan atau ada error, eja per huruf
            print(f"❌ Kata '{word}' tidak ditemukan, akan dieja.")
            for letter in word:
                letter_video_path = os.path.join(FOLDER_HURUF, letter.upper(), "01.mp4")
                if os.path.isfile(letter_video_path):
                    print(f"  - Menambahkan huruf '{letter.upper()}'")
                    
                    # Gunakan video huruf yang sudah diresize
                    resized_clip = get_resized_video_clip(letter_video_path, letter.upper())
                    video_clips.append(resized_clip)

        if not video_clips:
            print("Tidak ada klip video yang bisa diproses.")
            return None

        print(f"\n🎬 Menggabungkan {len(video_clips)} klip video yang sudah diresize...")
        try:
            # Karena semua video sudah memiliki ukuran yang sama, gunakan method="chain" untuk performa lebih baik
            final_clip = concatenate_videoclips(video_clips, method="chain")
            full_output_path = os.path.join(app.config['OUTPUT_FOLDER'], output_filename)
            
            # Render video final
            final_clip.write_videofile(
                full_output_path, 
                codec="libx264", 
                audio_codec="aac", 
                fps=TARGET_FPS,
                threads=4, 
                logger=None
            )
            
            # Melepaskan memori dari semua klip
            for clip in video_clips:
                clip.close()
            final_clip.close()
            
            print(f"\n🎉 Video berhasil dibuat: '{full_output_path}'")
            return output_filename
            
        except Exception as e:
            print(f"ERROR saat menggabungkan video: {e}")
            for clip in video_clips:
                clip.close()
            return None

def cleanup_temp_videos():
    """
    Membersihkan file video temporary yang sudah tidak digunakan.
    """
    try:
        if os.path.exists(TEMP_FOLDER):
            for file in os.listdir(TEMP_FOLDER):
                if file.endswith('.mp4'):
                    file_path = os.path.join(TEMP_FOLDER, file)
                    # Hapus file yang lebih dari 1 jam
                    if os.path.getctime(file_path) < (datetime.datetime.now().timestamp() - 3600):
                        os.remove(file_path)
                        print(f"Menghapus file temporary: {file}")
    except Exception as e:
        print(f"Warning: Gagal cleanup temporary files: {e}")

# ==============================================================================
# --- PEMUATAN MODEL WHISPER ---
# ==============================================================================
print("Sedang memuat model Whisper...")
try:
    model = whisper.load_model("base")
    print("Model Whisper berhasil dimuat.")
except Exception as e:
    print(f"Gagal memuat model: {e}")
    model = None

# ==============================================================================
# --- ROUTE FLASK ---
# ==============================================================================
@app.route('/')
def index():
    # Cleanup temporary files saat akses halaman utama
    cleanup_temp_videos()
    return render_template('index.html', transcribed_text=None, video_file=None, active_tab='text')

@app.route('/process_audio', methods=['POST'])
def process_audio():
    if model is None:
        flash("Model Whisper tidak berhasil dimuat.", "error")
        return redirect(url_for('index'))

    if 'audio_file' not in request.files:
        flash('Tidak ada file yang dipilih.', 'warning')
        return render_template('index.html', active_tab='audio')

    file = request.files['audio_file']
    if file.filename == '':
        flash('Tidak ada file yang dipilih.', 'warning')
        return render_template('index.html', active_tab='audio')

    if file:
        audio_filename = file.filename
        audio_filepath = os.path.join(app.config['UPLOAD_FOLDER'], audio_filename)
        file.save(audio_filepath)
        
        transcribed_text = ""
        video_result_file = None
        
        try:
            result = model.transcribe(audio_filepath, fp16=False)
            transcribed_text = result['text'].strip()
            
            if not transcribed_text:
                flash("Tidak ada teks yang terdeteksi dari audio.", "warning")
            else:
                flash("Transkripsi berhasil! Sekarang membuat video...", "info")
                timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                video_output_filename = f"output_{timestamp}.mp4"
                video_result_file = create_sign_language_video(transcribed_text, video_output_filename)
                
                if video_result_file:
                    flash("Video bahasa isyarat berhasil dibuat!", "success")
                else:
                    flash("Gagal membuat video. Pastikan semua video huruf/kata ada di folder yang benar.", "error")
        except Exception as e:
            flash(f"Terjadi error selama proses: {e}", "error")
        finally:
            if os.path.exists(audio_filepath):
                os.remove(audio_filepath)

        return render_template('index.html', transcribed_text=transcribed_text, video_file=video_result_file, active_tab='audio')

    return redirect(url_for('index'))

@app.route('/process_text', methods=['POST'])
def process_text():
    text_input = request.form.get('text_input')
    if not text_input or not text_input.strip():
        flash('Kolom teks tidak boleh kosong.', 'warning')
        return render_template('index.html', active_tab='text')
    
    transcribed_text = text_input.strip()
    video_result_file = None

    try:
        flash("Memproses teks untuk membuat video...", "info")
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        video_output_filename = f"output_{timestamp}.mp4"
        video_result_file = create_sign_language_video(transcribed_text, video_output_filename)

        if video_result_file:
            flash("Video bahasa isyarat berhasil dibuat!", "success")
        else:
            flash("Gagal membuat video. Pastikan semua video huruf/kata ada di folder yang benar.", "error")
    except Exception as e:
        flash(f"Terjadi error selama proses: {e}", "error")
        
    return render_template('index.html', transcribed_text=transcribed_text, video_file=video_result_file, active_tab='text')


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
import pandas as pd
import fasttext
import re
import json

# --- KONFIGURASI BARU DENGAN KALIBRASI ---
# 1. Naikkan threshold agar lebih ketat
SIMILARITY_THRESHOLD = 0.82
# 2. Kurangi jumlah tetangga yang dicari
NEIGHBORS_TO_FIND = 30

# 3. Pisahkan keyword berdasarkan tingkat kepercayaan
HIGH_CONFIDENCE_KEYWORDS = {
    "judi", "slot", "gacor", "togel", "poker", "casino", "taruhan", "bandar",
    "jackpot", "bet", "sabung", "rtp", "maxwin", "jp", "rungkad", "wd", "depo",
    "pragmatic", "pgsoft", "habanero", "slot88", "sbobet", "qris", "live draw",
    "bocoran angka", "paito", "prediksi jitu", "server kamboja", "scatter hitam",
    "mahjong ways", "gates of olympus", "bokep", "pornografi", "nude", "bugil",
    "telanjang", "skandal", "18plus", "asupan", "pemersatu bangsa", "open bo",
    "vcs", "colmek", "pap tt", "onlyfans", "webcam", "livecam", "grup tele", "link grup"
}
# Kata-kata ini hanya akan dicari jika tulisannya persis, tidak dicari variasinya
LOW_CONFIDENCE_KEYWORDS = {
    "situs", "deposit", "bonus", "referral", "withdraw", "resmi", "terpercaya",
    "amanah", "dana", "ovo", "gopay", "nonton", "streaming", "download",
    "premium", "private", "exclusive", "member", "agen"
}

# --- KONFIGURASI FILE ---
FILE_INPUT_CRAWL = 'hasil_crawling.json'
MODEL_FASTTEXT = 'cc.id.300.bin'
NAMA_FILE_OUTPUT = 'temuan_fasttext.json'

# --- PROSES ANALISIS DENGAN LOGIKA BARU ---
print("Memulai proses analisis (Mode Ter-kalibrasi)...")

# 1. Memuat data dan model
try:
    model_ft = fasttext.load_model(MODEL_FASTTEXT)
    df_crawl = pd.read_json(FILE_INPUT_CRAWL)
except Exception as e:
    print(f"Gagal memuat file atau model: {e}")
    exit()

# 2. Buat daftar pencarian yang lebih cerdas
print("Membangun daftar pencarian yang lebih fokus...")
# Mulai dengan semua keyword yang ada
all_search_words = HIGH_CONFIDENCE_KEYWORDS.union(LOW_CONFIDENCE_KEYWORDS)

# Cari "tetangga" HANYA untuk keyword yang paling berbahaya
for keyword in HIGH_CONFIDENCE_KEYWORDS:
    neighbors = model_ft.get_nearest_neighbors(keyword, k=NEIGHBORS_TO_FIND)
    for score, similar_word in neighbors:
        if score >= SIMILARITY_THRESHOLD:
            all_search_words.add(similar_word)

print(f"Total kata dalam daftar pencarian (setelah kalibrasi): {len(all_search_words)}")

# 3. Mencari di setiap halaman dengan daftar yang sudah fokus
hasil_temuan_fasttext = []
print("\n--- Memulai Pencarian di Setiap Halaman ---")
for index, row in df_crawl.iterrows():
    teks_bersih = re.sub(r'[^a-z0-9\s]', '', row['text'].lower())
    kata_di_halaman = set(teks_bersih.split())

    # Mencari irisan antara kata di halaman dengan daftar pencarian kita
    temuan_di_halaman = kata_di_halaman.intersection(all_search_words)

    if temuan_di_halaman:
        hasil_temuan_fasttext.append({
            'url': row['url'],
            'kata_ditemukan': list(temuan_di_halaman),
            'full_text': row['text']
        })

# --- SIMPAN HASIL ---
print(f"\n-> Ditemukan {len(hasil_temuan_fasttext)} halaman berpotensi (setelah kalibrasi).")
with open(NAMA_FILE_OUTPUT, 'w', encoding='utf-8') as f:
    json.dump(hasil_temuan_fasttext, f, ensure_ascii=False, indent=4)
print(f"Hasil temuan telah disimpan di file: {NAMA_FILE_OUTPUT}")
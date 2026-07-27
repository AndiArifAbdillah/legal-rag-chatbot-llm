# Panduan Menjalankan — Proyek Akhir PGABL

Chatbot Tim Legal berbasis RAG dengan Small Language Model yang di-*fine-tune* sendiri.

---

## Isi Folder

| Berkas | Keterangan |
|---|---|
| `Fine-tuning_submission_PGABL_Andi-Arif-Abdillah.ipynb` | Kriteria 1 — SFT dengan QLoRA + Unsloth |
| `GRPO_submission_PGABL_Andi-Arif-Abdillah.ipynb` | Kriteria 1 Advanced — RL dengan GRPOTrainer |
| `RAG_submission_PGABL_Andi-Arif-Abdillah.ipynb` | Kriteria 2 — pipeline RAG + antarmuka Gradio |
| `link_huggingface.txt` | Tautan model (ditimpa otomatis oleh notebook) |
| `requirements.txt` | Daftar dependensi |
| `PANDUAN_MENJALANKAN.md` | Berkas ini |

---

## Langkah 0 — Persiapan (sekali saja, ±10 menit)

### 1. Token Hugging Face
Buat token dengan akses **Write** di https://huggingface.co/settings/tokens

### 2. Token Weights & Biases (opsional)
Ambil API key di https://wandb.ai/authorize
Tanpa token ini notebook tetap jalan, hanya logging W&B yang dilewati.

### 3. Simpan sebagai Colab Secrets
Buka Colab → ikon **🔑** di sidebar kiri → **Add new secret**:

| Name | Value | Notebook access |
|---|---|---|
| `HF_TOKEN` | token Hugging Face Anda | aktif |
| `WANDB_API_KEY` | API key W&B Anda | aktif |

> Token **tidak boleh** ditulis langsung di dalam sel notebook — itu termasuk
> ketentuan penolakan submission. Seluruh notebook sudah membaca token lewat
> Colab Secrets / *environment variable* dan hanya menampilkannya ter-*mask*.

### 4. Aktifkan GPU
`Runtime` → `Change runtime type` → **T4 GPU** → `Save`

---

## Langkah 1 — Jalankan Berurutan

Ketiga notebook **wajib dijalankan sesuai urutan** karena saling bergantung:
Notebook 2 memuat model keluaran Notebook 1, dan Notebook 3 memuat model keluaran Notebook 2.

Jalankan **satu notebook per sesi Colab**, lalu `Runtime` → `Disconnect and delete runtime`
sebelum lanjut ke berikutnya, agar VRAM benar-benar bersih.

| Urutan | Notebook | Perkiraan Waktu (T4) | Keluaran |
|---|---|---|---|
| 1 | `Fine-tuning_...` | ±2–3 jam | Model SFT di Hugging Face |
| 2 | `GRPO_...` | ±1–2 jam | Model GRPO di Hugging Face |
| 3 | `RAG_...` | ±30–45 menit | Pipeline RAG + antarmuka Gradio |

Cara menjalankan: `Runtime` → `Run all`, lalu tunggu hingga selesai.

---

## Langkah 2 — Unduh Hasil

Setelah ketiganya selesai:

1. Tiap notebook: `File` → `Download` → **Download .ipynb**
   Pastikan mengunduh **setelah** semua sel dijalankan, agar output ikut terekam.
   Notebook tanpa output akan ditolak reviewer.
2. Unduh `link_huggingface.txt` yang dihasilkan Notebook 2 (sudah memuat ketiga tautan),
   lalu gunakan untuk menggantikan berkas placeholder di folder ini.
3. Nama berkas sudah memakai nama Anda — tidak perlu diubah lagi.
4. Jalankan pengemas, yang akan memeriksa kesiapan lalu membuat zip:

   ```
   python buat_submission.py
   ```

   Skrip menolak mengemas bila ada notebook tanpa output, placeholder yang belum
   diganti, atau token yang tak sengaja tersimpan di dalam notebook. Untuk sekadar
   memeriksa tanpa membuat zip: `python buat_submission.py --periksa`

   Hasilnya: `PGABL_Andi-Arif-Abdillah.zip`

---

## Yang Perlu Diperiksa Sebelum Mengirim

- [ ] Ketiga notebook terunduh **beserta output**-nya (grafik loss, tabel, jawaban model terlihat)
- [ ] Sel identitas dan nama berkas sudah memakai nama Anda (sudah terisi otomatis)
- [ ] `link_huggingface.txt` memuat tautan asli, bukan `<username>`
- [ ] Ketiga repositori Hugging Face berstatus **Public** (notebook sudah memverifikasi lewat `assert`)
- [ ] Tidak ada token yang tertulis langsung di dalam sel

---

## Penyelesaian Masalah

### `ERROR: pip's dependency resolver ... unsloth requires ... which is incompatible`
Muncul di sel instalasi bila `transformers`/`trl`/`datasets` ter-upgrade melebihi batas
versi Unsloth. Notebook versi terbaru sudah tidak melakukannya. Untuk memulihkan sesi
yang sudah terlanjur: **Runtime → Disconnect and delete runtime**, upload ulang notebook
dari folder ini, lalu Run all. Atau jalankan sel darurat berikut lalu restart session:

```
!pip uninstall -y transformers trl datasets peft
!pip install -q unsloth unsloth_zoo
```

Prinsipnya: cukup `pip install unsloth unsloth_zoo`; biarkan Unsloth yang menentukan
versi paket inti. Jangan meng-`--upgrade` transformers/trl/datasets setelahnya.

### `CUDA out of memory`
Turunkan nilai berikut, lalu `Runtime` → `Restart session` sebelum menjalankan ulang.

| Notebook | Ubah | Dari → Ke |
|---|---|---|
| Fine-tuning | `MAX_SEQ_LENGTH` | 1024 → 512 |
| Fine-tuning | `batch_size` pada `run_experiment` | 2 → 1 (naikkan `grad_accum` ke 8) |
| GRPO | `NUM_GENERATIONS` | 4 → 2 |
| GRPO | `MAX_COMPLETION_LENGTH` | 256 → 128 |
| GRPO | `GPU_MEM_UTIL` | 0.50 → 0.40 |

### GRPO berjalan sangat lambat
Berarti vLLM gagal dimuat dan sistem memakai mode standar (cek keluaran `USE_VLLM`).
Turunkan `MAX_STEPS` dari 150 ke 60–80. Hasilnya tetap sah — reward tetap naik,
hanya kenaikannya lebih landai.

### `gdown` gagal mengunduh PDF
Biasanya karena kuota Google Drive. Notebook 3 sudah menyediakan sel cadangan untuk
unggah manual — unduh keempat PDF ke komputer Anda lalu unggah lewat sel tersebut.
Keempat dokumen wajib dipakai seluruhnya:

| Berkas | Materi |
|---|---|
| `PP Nomor 5 Tahun 2021.pdf` | Perizinan Berusaha Berbasis Risiko |
| `PP Nomor 35 Tahun 2021.pdf` | PKWT, Alih Daya, Waktu Kerja & Istirahat, PHK |
| `PP Nomor 51 Tahun 2023.pdf` | Perubahan PP 36/2021 tentang Pengupahan |
| `UU Nomor 6 Tahun 2023.pdf` | Penetapan Perppu 2/2022 tentang Cipta Kerja |

Notebook 3 Bagian 11.3 memuat `assert` yang memverifikasi keempatnya terindeks.

### Colab terputus di tengah training
Gunakan konfigurasi yang lebih ringan di atas, atau jalankan hanya satu eksperimen
per sesi (jalankan `exp1`, unduh notebook, lalu `exp2` di sesi baru).

### Sesi Colab kehabisan waktu saat menjalankan dua eksperimen
Eksperimen 2 dapat dijalankan di sesi terpisah. Adapter tiap eksperimen sudah otomatis
disimpan ke direktori `adapters/`, dan riwayat log ke `outputs/*_log_history.json`.

---

## Peta Kriteria → Lokasi Bukti

### Kriteria 1 — Fine-tuning (target Advanced)
| Ketentuan | Notebook | Bagian |
|---|---|---|
| Mapping dataset ke Chat Template via `datasets.map()` | 1 | 2.2 |
| Print dataset sebelum & sesudah mapping | 1 | 2.1 & 2.3 |
| QLoRA 4-bit + double quantization | 1 | 1 |
| LoRA pada MHA dan FFN | 1 | 1.1 |
| SFTTrainer ≥ 800 steps tanpa OOM | 1 | 4.1 & 4.2 |
| Split train/validation + `eval_strategy="steps"` | 1 | 3 & 4 |
| Dua eksperimen hyperparameter + analisis kurva | 1 | 4 & 5 |
| Push `merged_16bit` | 1 | 7 |
| GRPO + 4 reward function | 2 | 3 & 5 |
| Test case wajib menampilkan `<think>` | 2 & 3 | 7 / 11.1 |

### Kriteria 2 — RAG (target Advanced)
| Ketentuan | Notebook | Bagian |
|---|---|---|
| PDF + text splitter chunk & overlap eksplisit | 3 | 2 & 3 |
| Embedding open-source → FAISS + ChromaDB lokal | 3 | 4 & 5.2 |
| Prompt `{context}` + `{question}` + model sendiri | 3 | 8 & 10 |
| Antarmuka Gradio | 3 | 12 |
| Metadata enrichment | 3 | 2 |
| Metadata filtering + sitasi | 3 | 6 |
| Ensemble Retriever berbobot, k = 5 | 3 | 5.1 |
| Parent-Child Retriever | 3 | 3 & 5.2 |
| HyDE ≥ 2 jawaban hipotetis | 3 | 9 |
| Reranker Cross-Encoder → Top-3 | 3 | 7 |
| Threshold Top-1 → fallback DuckDuckGo | 3 | 7 & 10 |

---

## Ringkasan Arsitektur

**Model:** `unsloth/Qwen2.5-1.5B` (versi **base**, bukan instruct)
Dipilih agar kemampuan instruksi benar-benar lahir dari proses SFT sendiri — memakai model
instruct pihak ketiga termasuk ketentuan penolakan submission.

**Alur:** Base model → SFT QLoRA (ChatML, 800 steps × 2 eksperimen) → GRPO (4 reward function,
kemampuan `<think>`) → dipakai sebagai generator pada pipeline RAG.

**RAG:** HyDE (2 hipotesis) → Ensemble BM25 0.4 + FAISS 0.6 (k=5) → Cross-Encoder Reranker
(Top-3) → cek threshold skor Top-1 → dokumen lokal (diperluas ke parent chunk) atau
DuckDuckGo → prompt `{context}` + `{question}` → jawaban dengan `<think>` + sitasi.

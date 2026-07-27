# Asisten Hukum Internal — Fine-tuned SLM + RAG

Chatbot tanya-jawab hukum untuk tim legal, dibangun dari nol: sebuah *Small Language Model*
di-*fine-tune* sendiri, diselaraskan dengan reinforcement learning, lalu disambungkan ke
pipeline **Retrieval-Augmented Generation** di atas empat peraturan perundang-undangan
Republik Indonesia.

Proyek akhir kelas **Pengembangan Generative AI berbasis LLM** (Dicoding).
Dinilai **⭐⭐⭐⭐⭐ — Advanced pada kedua kriteria.**

---

## Masalah yang Diselesaikan

Tim legal harus menjawab pertanyaan dari tumpukan dokumen hukum yang panjang dan berlapis.
Menyerahkannya ke AI publik bukan pilihan: dokumen internal bersifat rahasia, dan model umum
tidak mengenal regulasi yang dipakai perusahaan — jawabannya bisa terdengar meyakinkan tetapi
sebenarnya keliru.

Sistem ini menjawab ketiga kekhawatiran itu:

- **Rahasia** — embedding, vector database, dan model generator seluruhnya berjalan lokal.
- **Akurat** — jawaban dibatasi pada dokumen yang berhasil di-*retrieve*, bukan ingatan model.
- **Dapat dipertanggungjawabkan** — setiap jawaban membawa sitasi sampai tingkat pasal dan halaman.

---

## Arsitektur

```
                       Pertanyaan Tim Legal
                                │
                  ┌─────────────▼─────────────┐
                  │  HyDE Query Transformation │  2 jawaban hipotetis
                  └─────────────┬─────────────┘
                 ┌──────────────┴──────────────┐
        ┌────────▼────────┐          ┌─────────▼────────┐
        │  BM25 Retriever │          │ FAISS (semantik) │
        │  keyword · 0.4  │          │  vektor  · 0.6   │
        └────────┬────────┘          └─────────┬────────┘
                 └──────────────┬──────────────┘
                     Ensemble Retriever (k = 5)
                                │
                  ┌─────────────▼──────────────┐
                  │  Cross-Encoder Reranker    │  Top-3
                  └─────────────┬──────────────┘
                                │
                   skor Top-1 ≥ threshold ?
                       ┌────────┴────────┐
                    ya │                 │ tidak
              ┌────────▼───────┐  ┌──────▼─────────┐
              │  Parent-Child  │  │   DuckDuckGo   │
              │  konteks luas  │  │   Web Search   │
              └────────┬───────┘  └──────┬─────────┘
                       └────────┬────────┘
                  prompt {context} + {question}
                                │
                  ┌─────────────▼──────────────┐
                  │  Model hasil fine-tuning   │  <think> penalaran </think>
                  └─────────────┬──────────────┘
                       Jawaban + Sitasi
```

---

## Pilar 1 — Fine-tuning ([`01_finetuning_qlora.ipynb`](notebooks/01_finetuning_qlora.ipynb))

| Aspek | Pilihan |
|---|---|
| Base model | `unsloth/Qwen2.5-1.5B` — versi **base**, bukan instruct |
| Metode | QLoRA 4-bit NF4 + *double quantization* |
| Adapter LoRA | Multi-Head Attention (`q,k,v,o_proj`) **dan** Feed Forward Network (`gate,up,down_proj`) |
| Chat template | ChatML |
| Dataset | [`Ichsan2895/alpaca-gpt4-indonesian`](https://huggingface.co/datasets/Ichsan2895/alpaca-gpt4-indonesian) — 49.969 baris |

Model **base** dipilih dengan sengaja: kemampuan mengikuti instruksi harus benar-benar lahir
dari proses SFT sendiri, bukan diwarisi dari model instruct pihak ketiga.

**Dua eksperimen hyperparameter** dijalankan masing-masing 800 steps penuh agar kurva loss-nya
sebanding:

| | Eksperimen 1 — Agresif | Eksperimen 2 — Konservatif |
|---|---|---|
| LoRA rank / alpha | 16 / 16 | 32 / 32 |
| Dropout | 0.0 | 0.05 |
| Learning rate | 2e-4 | 1e-4 |
| Scheduler | linear | cosine |
| Warmup | 10 | 80 |
| Durasi | 36,7 menit | 41,8 menit |

Peak VRAM 8,45 GB pada Tesla T4 — tanpa OOM. Pemenang dipilih otomatis berdasarkan
*eval loss* terendah dengan penalti bila kurvanya berbalik naik.

## Pilar 2 — GRPO ([`02_grpo_reasoning.ipynb`](notebooks/02_grpo_reasoning.ipynb))

Menyelaraskan model agar menuliskan proses berpikirnya di dalam tag `<think>` sebelum menjawab.
Empat *reward function* dirancang dan diuji unit:

| Fungsi | Peran |
|---|---|
| `format_reward_func` | *Reward shaping* bertahap untuk kepatuhan format (maks +1.0, penalti −0.5 bila tag ganda) |
| `reasoning_length_reward` | Poin bertingkat menurut panjang penalaran; toleran bila terpotong batas token |
| `correctness_reward` | Kedekatan dengan *ground truth* via containment + ROUGE-L |
| `language_reward_func` | +1.0 untuk Bahasa Indonesia murni, −0.5 bila beralih ke Inggris |

Mitigasi OOM: `num_generations=2`, `max_completion_length=192`, gradient checkpointing.

## Pilar 3 — RAG ([`03_rag_pipeline.ipynb`](notebooks/03_rag_pipeline.ipynb))

Basis pengetahuan — **1.949 halaman**, keseluruhannya diindeks:

| Dokumen | Materi |
|---|---|
| PP 5/2021 | Perizinan Berusaha Berbasis Risiko |
| PP 35/2021 | PKWT, Alih Daya, Waktu Kerja & Istirahat, PHK |
| PP 51/2023 | Perubahan PP 36/2021 tentang Pengupahan |
| UU 6/2023 | Penetapan Perppu 2/2022 tentang Cipta Kerja |

| Komponen | Implementasi |
|---|---|
| Chunking | Parent 2000/200, Child 400/80 — pemisah mengikuti struktur hukum (Pasal → BAB → paragraf) |
| Embedding | `paraphrase-multilingual-mpnet-base-v2` (open-source) |
| Vector DB | FAISS (7.766 vektor) + ChromaDB, keduanya lokal |
| Metadata | Jenis, nomor, tahun, judul, pasal, bab, halaman — otomatis diekstrak |
| Retrieval | Ensemble BM25 (0.4) + FAISS (0.6), k=5 |
| Konteks | Parent-Child — dicari pada potongan kecil, konteks dikirim dari potongan besar |
| Query | HyDE, 2 jawaban hipotetis |
| Reranking | `BAAI/bge-reranker-base` → Top-3 |
| Fallback | Skor Top-1 < threshold → DuckDuckGo Search |
| Antarmuka | Gradio |

### Catatan implementasi yang menarik

**Deteksi jenis dokumen.** Preambul sebuah Peraturan Pemerintah hampir selalu mengutip
*"Undang-Undang Nomor ..."* pada bagian Mengingat. Mencari kata "Undang-Undang" yang pertama
ditemukan akan salah melabeli tiga dari empat dokumen. Solusinya: pilih berdasarkan **posisi
kemunculan paling awal**, karena judul resmi selalu berada di bagian teratas.

**Penghitungan ayat.** Pola `(1)` hanya dihitung bila berada di awal baris. Tanpa batasan itu,
rujukan silang seperti *"sebagaimana dimaksud pada ayat (1)"* ikut terhitung.

**Batas batch ChromaDB.** Korpus ini menghasilkan 7.766 *child chunk*, melebihi batas satu
operasi upsert. Dokumen dimasukkan bertahap per 100 halaman.

---

## Model

| Repositori | Isi |
|---|---|
| [`Qwen2.5-1.5B-Instruct-ID-PGABL`](https://huggingface.co/AndiArifAbdillah/Qwen2.5-1.5B-Instruct-ID-PGABL) | Hasil SFT, `merged_16bit` |
| [`...-PGABL-lora`](https://huggingface.co/AndiArifAbdillah/Qwen2.5-1.5B-Instruct-ID-PGABL-lora) | Adapter LoRA |
| [`...-PGABL-GRPO`](https://huggingface.co/AndiArifAbdillah/Qwen2.5-1.5B-Instruct-ID-PGABL-GRPO) | Hasil GRPO, dipakai sebagai generator RAG |

---

## Menjalankan

Notebook ditujukan untuk **Google Colab T4** (GPU 16 GB). Jalankan berurutan — tiap notebook
memakai keluaran notebook sebelumnya.

```bash
pip install -r requirements.txt
```

Token Hugging Face dibaca dari *Colab Secrets* / *environment variable* dengan nama `HF_TOKEN`,
tidak pernah ditulis di dalam notebook. Panduan lengkap beserta penanganan OOM ada di
[`PANDUAN_MENJALANKAN.md`](PANDUAN_MENJALANKAN.md).

> Catatan: sel uji inferensi pada Notebook 1 dan sel training pada Notebook 2 menyisakan error
> karena runtime Colab ter-restart dan kuota GPU *free tier* habis saat pengerjaan. Proses
> training SFT, evaluasi, dan pengunggahan model tetap tuntas dan dapat diverifikasi melalui
> tautan Hugging Face di atas.

---

## Penilaian

| Kriteria | Level |
|---|---|
| Fine-tuning LLM | **Advanced** |
| Sistem RAG | **Advanced** |

Kutipan dari reviewer atas Kriteria 2:

> Eksekusi yang sempurna dan sangat komprehensif! Pipeline RAG yang Anda kembangkan sudah
> sepenuhnya mencerminkan arsitektur skala produksi.

---

## Lisensi

MIT — lihat [LICENSE](LICENSE).
Dokumen peraturan perundang-undangan yang dirujuk merupakan dokumen publik Republik Indonesia
dan tidak disertakan dalam repositori ini.

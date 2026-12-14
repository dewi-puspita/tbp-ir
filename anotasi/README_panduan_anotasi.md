# Panduan Pengisian File Anotasi

Halo, annotator! 👋

Dokumen ini menjelaskan cara mengisi file Excel anotasi. Baca panduan
ini sebelum mulai mengerjakan agar semua annotator menggunakan cara yang
sama.

## 1. Tujuan anotasi

Kalian diminta membaca ulasan pengguna, lalu menentukan:

1.  **Sentimen**: apakah ulasan bernada positif, negatif, atau netral?
2.  **Emosi**: emosi apa yang terlihat dari ulasan?
3.  **Evidence span**: bagian teks mana yang menjadi bukti untuk label
    tersebut?
4.  **Rationale**: alasan mengapa label itu dipilih.

Setiap annotator akan menerima 100 ulasan yang sama. Kerjakan secara
**mandiri** berdasarkan pemahaman dan panduan ini.

> **Penting:** Jangan berdiskusi atau menyamakan jawaban dengan
> annotator lain selama proses anotasi mandiri. Jangan mencari atau
> membuka file master yang berisi label asli dataset. Tujuannya agar
> hasil setiap annotator benar-benar independen.

## 2. Isi file Excel

File Excel memiliki empat sheet:

  Nama sheet           Kegunaan                                    Perlu diisi?
  -------------------- ------------------------------------------- --------------
  `Petunjuk`           Petunjuk singkat di dalam Excel             Tidak
  `Annotation_Label`   Mengisi label sentimen dan emosi            Ya
  `Evidence_Span`      Mencatat potongan teks yang menjadi bukti   Ya
  `Annotation_Notes`   Menjelaskan alasan dan catatan anotasi      Ya

Kerjakan tiga sheet yang bertanda **Ya**. Sheet `Petunjuk` hanya dibaca.

## 3. Sheet `Annotation_Label` --- menentukan label

Di sheet ini, baca teks pada kolom `content`, lalu isi dua kolom
berikut:

-   `sentiment_label`
-   `emotion_label`

Kolom `review_id` dan `content` sudah disediakan. **Jangan mengubah atau
menghapus keduanya.**

### A. Pilihan label sentimen

Pilih satu label untuk setiap ulasan:

  -----------------------------------------------------------------------
  Label                   Arti sederhana          Contoh ungkapan
  ----------------------- ----------------------- -----------------------
  `Positive`              Pengguna menyampaikan   "bagus", "membantu",
                          penilaian atau          "mudah digunakan"
                          pengalaman baik         

  `Negative`              Pengguna menyampaikan   "error", "susah",
                          penilaian atau          "mengecewakan"
                          pengalaman buruk        

  `Neutral`               Ulasan tidak            Informasi atau
                          menunjukkan penilaian   pernyataan biasa tanpa
                          positif atau negatif    penilaian yang jelas
                          yang jelas              
  -----------------------------------------------------------------------

### B. Pilihan label emosi

Pilih satu label emosi yang paling sesuai dengan ulasan:

  Label       Arti sederhana
  ----------- ---------------------------------------------------------
  `Happy`     Senang, gembira, atau puas
  `Love`      Menunjukkan rasa suka, sayang, atau apresiasi yang kuat
  `Anger`     Marah, kesal, atau frustrasi
  `Fear`      Takut, khawatir, atau cemas
  `Sad`       Sedih atau merasa kehilangan/kecewa secara emosional
  `Neutral`   Tidak terlihat emosi tertentu dengan jelas

### C. Aturan penting

-   Setiap review hanya boleh memiliki **satu label sentimen** dan
    **satu label emosi**.
-   Pilih label yang paling mewakili keseluruhan ulasan.
-   Jangan memilih label hanya berdasarkan satu kata tanpa membaca
    konteks kalimat.
-   Gunakan pilihan dropdown yang tersedia jika muncul.
-   Jika ulasan sulit dipahami atau buktinya tidak jelas, tetap lakukan
    penilaian terbaik berdasarkan guideline. Catat keraguan di
    `Annotation_Notes`.

### D. Contoh

Ulasan:

> "Aplikasi ini sangat membantu dan mudah digunakan."

Contoh label:

-   `sentiment_label`: `Positive`
-   `emotion_label`: `Happy`

Contoh ini hanya ilustrasi. Untuk ulasan lain, tentukan label
berdasarkan isi dan konteks ulasannya.

## 4. Sheet `Evidence_Span` --- mencatat bukti dari teks

Evidence span adalah **potongan kata atau kalimat yang benar-benar ada
di dalam ulasan dan menjadi alasan pemilihan label**.

Jangan menulis ulang dengan kata-kata sendiri. Salin bagian yang relevan
dari teks ulasan.

### Arti setiap kolom

  -----------------------------------------------------------------------
  Kolom                               Apa yang harus diisi?
  ----------------------------------- -----------------------------------
  `review_id`                         ID ulasan yang sedang dikerjakan.

  `target_dimension`                  Pilih `Sentiment` jika bukti
                                      mendukung sentimen, atau `Emotion`
                                      jika bukti mendukung emosi.

  `target_label`                      Pilih label yang sama dengan label
                                      pada sheet `Annotation_Label` untuk
                                      dimensi tersebut.

  `evidence_text`                     Salin kata/frasa dari ulasan yang
                                      menjadi bukti.

  `start_char`                        Posisi karakter pertama dari
                                      evidence di teks asli.

  `end_char`                          Posisi karakter tepat setelah
                                      karakter terakhir evidence.

  `evidence_type`                     Pilih `Explicit` atau `Implicit`.
  -----------------------------------------------------------------------

### A. Cara menentukan evidence

Contoh ulasan:

> "Aplikasi ini sangat membantu dan mudah digunakan."

Contoh pencatatan:

  --------------------------------------------------------------------------------
  review_id      target_dimension   target_label   evidence_text   evidence_type
  -------------- ------------------ -------------- --------------- ---------------
  C_00001        Sentiment          Positive       sangat membantu Explicit

  C_00001        Emotion            Happy          sangat membantu Implicit
  --------------------------------------------------------------------------------

Contoh di atas hanya menunjukkan format. Satu potongan teks dapat
mendukung lebih dari satu dimensi jika memang masuk akal. Pastikan
labelnya tetap sama dengan label yang dipilih pada `Annotation_Label`.

### B. Explicit dan Implicit

-   **Explicit**: bukti disampaikan secara langsung. Contoh: "saya
    senang", "saya marah", "aplikasinya bagus".
-   **Implicit**: bukti tidak menyebutkan emosi atau penilaian secara
    langsung, tetapi maknanya dapat dipahami dari konteks. Contoh:
    "sudah mencoba berkali-kali tetapi tetap tidak bisa masuk" dapat
    menunjukkan frustrasi atau pengalaman negatif.

Jangan memaksakan evidence implicit jika maknanya tidak cukup jelas.

### C. Jika ada lebih dari satu evidence

Satu review boleh memiliki beberapa evidence span. Jika menemukan dua
potongan berbeda yang mendukung label yang sama, tulis pada **baris
terpisah** dengan `review_id` yang sama.

Contoh: - Baris pertama: evidence "sering error". - Baris kedua:
evidence "tidak bisa dibuka".

Jangan membuat label tambahan. Dalam skema anotasi ini, satu review
tetap memiliki satu label sentimen dan satu label emosi.

### D. Mengisi posisi karakter (`start_char` dan `end_char`)

Posisi karakter digunakan untuk menunjukkan letak evidence secara tepat
di teks asli.

-   Penghitungan dimulai dari **0**.
-   `start_char` adalah posisi karakter pertama evidence.
-   `end_char` adalah posisi setelah karakter terakhir evidence
    (*end-exclusive*).
-   Spasi dan tanda baca juga dihitung sebagai karakter.

Jika belum yakin menghitung posisi karakter, **jangan menebak**.
Kosongkan dulu dan tanyakan kepada koordinator apakah posisi tersebut
akan dilengkapi dengan bantuan teknis setelah anotasi. Pastikan
`evidence_text` tetap disalin persis dari ulasan.

## 5. Sheet `Annotation_Notes` --- menulis alasan dan catatan

Sheet ini digunakan untuk menjelaskan alasan pemilihan label dan
mencatat jika ada kesulitan.

### Arti setiap kolom

  -----------------------------------------------------------------------
  Kolom                               Apa yang harus diisi?
  ----------------------------------- -----------------------------------
  `review_id`                         ID ulasan. Sudah disediakan, jangan
                                      diubah.

  `rationale`                         Alasan singkat mengapa label
                                      sentimen dan emosi dipilih.

  `evidence_status`                   Pilih `Sufficient` atau
                                      `Insufficient`.

  `uncertainty_note`                  Tulis bagian yang membingungkan
                                      atau alasan jika masih ragu. Jika
                                      tidak ada, boleh dikosongkan.

  `annotator_confidence`              Tingkat keyakinan: `High`,
                                      `Medium`, atau `Low`.
  -----------------------------------------------------------------------

### A. Menulis rationale

Tuliskan alasan dengan kalimat sederhana dan berdasarkan isi ulasan.
Jelaskan mengapa teks tersebut mendukung label yang dipilih.

Contoh ulasan:

> "Aplikasi ini sangat membantu dan mudah digunakan."

Contoh rationale:

> "Ulasan memberikan penilaian positif karena pengguna menyebut aplikasi
> sangat membantu dan mudah digunakan. Ungkapan tersebut juga
> menunjukkan kepuasan."

Hindari rationale yang terlalu umum seperti "karena positif" atau
"karena terlihat marah". Jelaskan bukti atau konteksnya.

### B. Evidence status

-   `Sufficient`: teks memiliki bukti yang cukup untuk mendukung label.
-   `Insufficient`: teks terlalu singkat, tidak jelas, atau tidak
    memiliki bukti yang cukup untuk menentukan label dengan yakin.

**Ingat:** `Insufficient` bukan berarti label otomatis `Neutral`. Label
sentimen/emosi dan status kecukupan evidence adalah dua hal yang
berbeda.

Jika bukti untuk sentimen dan emosi berbeda tingkat kecukupannya,
jelaskan perbedaannya di `uncertainty_note` agar koordinator dapat
memahaminya.

### C. Annotator confidence

-   `High`: yakin dengan label dan evidence yang dipilih.
-   `Medium`: cukup yakin, tetapi masih ada sedikit keraguan.
-   `Low`: masih ragu dalam menentukan label atau evidence.

Jika memilih `Medium` atau `Low`, tuliskan penyebab keraguan di
`uncertainty_note`.

## 6. Urutan pengerjaan yang disarankan

Untuk setiap review, ikuti langkah berikut:

1.  Baca satu ulasan sampai selesai di `Annotation_Label`.
2.  Tentukan satu label sentimen dan satu label emosi.
3.  Catat label tersebut pada kolom yang tersedia.
4.  Buka `Evidence_Span`, lalu catat potongan teks yang mendukung label
    sentimen dan emosi.
5.  Buka `Annotation_Notes`, lalu tulis rationale, evidence status,
    catatan keraguan jika ada, dan confidence.
6.  Lanjutkan ke review berikutnya sampai semua 100 review selesai.

Tidak harus berpindah sheet untuk setiap review jika ingin mengerjakan
satu sheet sekaligus. Yang penting, semua data terisi dan `review_id`
pada ketiga sheet cocok.

## 7. Hal yang perlu diingat

-   Kerjakan seluruh 100 review yang diberikan.
-   Jangan mengubah `review_id` atau teks pada kolom `content`.
-   Jangan melihat label asli dataset atau file master koordinator.
-   Jangan berdiskusi tentang jawaban dengan annotator lain sebelum
    anotasi mandiri selesai.
-   Evidence harus berupa potongan teks asli, bukan parafrasa.
-   Satu review hanya memiliki satu label sentimen dan satu label emosi.
-   Jika ragu, jangan asal menebak. Catat keraguan di
    `uncertainty_note`.
-   Simpan file secara berkala dan jangan mengubah nama kolom atau nama
    sheet.

## 8. Setelah selesai

Sebelum mengirim file kepada koordinator, periksa kembali:

-   [ ] Semua 100 review sudah memiliki label sentimen.
-   [ ] Semua 100 review sudah memiliki label emosi.
-   [ ] Evidence span sudah dicatat untuk label yang didukung teks.
-   [ ] Rationale dan catatan sudah diisi sesuai kebutuhan.
-   [ ] Tidak ada `review_id` yang terhapus atau berubah.
-   [ ] File sudah disimpan.

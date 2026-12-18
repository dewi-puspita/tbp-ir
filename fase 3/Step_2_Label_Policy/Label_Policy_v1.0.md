# LABEL POLICY v1.0
## Evidence-Aware Sentiment & Emotion Classification

| Metadata | Keterangan |
|---|---|
| Nama kebijakan | Evidence-Aware Sentiment & Emotion Label Policy |
| Versi | 1.0 |
| Status | Draft tervalidasi |
| Dataset | Multilabel Multiclass Sentiment and Emotion Dataset from Indonesian Mobile Application Review |
| Referensi utama | Riccosan & Saputra (2023) |
| Data train | 300 ulasan |
| Dimensi klasifikasi | Sentiment dan Emotion |
| Bahasa | Bahasa Indonesia informal dan campuran bahasa |

> **Catatan:** Dokumen ini merupakan adaptasi metodologi dataset untuk proyek Evidence-Aware Sentiment & Emotion. Aturan evidence span, confidence, abstention, dan penggunaan domain merupakan pengembangan proyek, bukan seluruhnya metode asli jurnal.

---

# 1. Purpose and Scope

## 1.1 Tujuan

Label Policy merupakan pedoman bagi sistem untuk mengidentifikasi dan mengklasifikasikan sentimen serta emosi dalam ulasan aplikasi berbahasa Indonesia. Kebijakan ini bertujuan menjaga konsistensi klasifikasi dengan mempertimbangkan definisi label, hubungan sentimen dan emosi, konteks ulasan, serta bukti tekstual yang mendukung keputusan.

Dokumen ini menjadi salah satu sumber pengetahuan dalam sistem Evidence-Aware Sentiment & Emotion berbasis Information Retrieval dan Large Language Model (LLM).

## 1.2 Cakupan

Kebijakan ini mencakup:
- Tiga label sentimen: Positive, Negative, dan Neutral.
- Enam label emosi: Happy, Love, Anger, Fear, Sad, dan Neutral.
- Pemetaan sentimen dan emosi sesuai skema dataset.
- Interpretasi konteks, ekspresi implisit, dan ulasan campuran.
- Pemahaman bahasa informal dan variasi penulisan.
- Penggunaan domain sebagai konteks pendukung.
- Pemilihan evidence span.
- Penilaian kecukupan bukti, confidence, dan abstention.

## 1.3 Batasan

Setiap ulasan memiliki satu label sentimen dan satu label emosi. Sistem tidak mengeluarkan beberapa label untuk satu dimensi. Apabila bukti tidak cukup untuk menghasilkan keputusan yang dapat dipertanggungjawabkan, sistem dapat melakukan abstention sesuai aturan kebijakan ini.

Kebijakan ini dikembangkan untuk konteks ulasan aplikasi mobile dan tidak otomatis berlaku sebagai standar universal untuk seluruh domain analisis sentimen.

# 2. Label Taxonomy and Definitions

## 2.1 Sentiment Labels

| Label | Definisi |
|---|---|
| **Positive** | Ulasan yang menunjukkan penilaian atau pengalaman positif, seperti kepuasan, manfaat, kemudahan, kualitas baik, atau apresiasi terhadap aplikasi maupun layanan. |
| **Negative** | Ulasan yang menunjukkan penilaian atau pengalaman negatif, seperti keluhan, ketidakpuasan, gangguan, kegagalan layanan, atau kritik. |
| **Neutral** | Ulasan yang tidak menunjukkan polaritas positif maupun negatif secara jelas setelah konteks keseluruhan diperiksa, seperti informasi faktual, pertanyaan, atau saran tanpa evaluasi tegas. |

## 2.2 Emotion Labels

| Label | Definisi |
|---|---|
| **Happy** | Ekspresi kegembiraan, kesenangan, kepuasan, antusiasme, optimisme, kebanggaan, atau kelegaan. |
| **Love** | Ekspresi rasa suka, kasih, cinta, ketertarikan, kepedulian, kelembutan, atau afeksi terhadap objek yang dibahas. |
| **Anger** | Ekspresi kejengkelan, kekesalan, frustrasi, kemarahan, kebencian, rasa muak, atau dendam. |
| **Fear** | Ekspresi ketakutan, kecemasan, kegugupan, kepanikan, kegelisahan, kekhawatiran, atau rasa terancam. |
| **Sad** | Ekspresi kesedihan, penderitaan, kekecewaan emosional, penyesalan, rasa kehilangan, kesepian, atau duka. |
| **Neutral** | Tidak ditemukan makna emosional yang cukup jelas untuk dikategorikan ke dalam lima kelompok emosi lainnya setelah konteks diperiksa. |

Definisi emosi mengadaptasi Emotion Hierarchy yang digunakan oleh Riccosan dan Saputra (2023). Daftar kata pada Bagian 4 merupakan referensi semantik, bukan daftar pencocokan mutlak.

# 3. Sentiment–Emotion Mapping Rules

Mengikuti skema anotasi Riccosan dan Saputra (2023), pemetaan label yang digunakan adalah:

| Sentiment | Emotion |
|---|---|
| Positive | Happy, Love |
| Negative | Anger, Sad, Fear |
| Neutral | Neutral |

## 3.1 Aturan Konsistensi

1. Positive–Happy dan Positive–Love merupakan pasangan yang sesuai dengan skema dataset.
2. Negative–Anger, Negative–Sad, dan Negative–Fear merupakan pasangan yang sesuai dengan skema dataset.
3. Neutral–Neutral merupakan pasangan yang sesuai dengan skema dataset.
4. Sistem harus menghasilkan pasangan label yang konsisten dengan pemetaan tersebut.
5. Pasangan di luar pemetaan harus ditandai sebagai konflik atau ketidakpastian dan diperiksa kembali.
6. Pemetaan ini merupakan karakteristik dataset yang digunakan, bukan aturan universal untuk semua penelitian sentimen dan emosi.

## 3.2 Urutan Pengambilan Keputusan

Sistem menginterpretasikan isi ulasan untuk menentukan emosi yang paling sesuai dengan konteks. Setelah itu, sentimen diperiksa berdasarkan pemetaan pada Bagian 3.

Jika emosi tidak dapat ditentukan dengan cukup yakin, sistem tidak boleh memaksakan pasangan label hanya untuk memenuhi pemetaan. Sistem harus mempertimbangkan Neutral apabila memang tidak terdapat emosi spesifik, atau abstention apabila interpretasi tidak dapat dipastikan.

# 4. Emotion Hierarchy and Lexical References

Penelitian Riccosan dan Saputra (2023) menggunakan Emotion Hierarchy yang diterjemahkan ke bahasa Indonesia sebagai referensi anotasi.

| Emosi | Kelompok makna dan contoh ekspresi |
|---|---|
| **Love** | Pujaan, kasih, cinta, kegemaran, kesukaan, daya tarik, kepedulian, kelembutan, belas kasih, gairah, hasrat, jatuh hati, rindu. |
| **Happy** | Kebahagiaan, kegembiraan, keriangan, sukacita, kesenangan, kenikmatan, kepuasan, antusiasme, semangat, optimisme, harapan, kebanggaan, kemenangan, kelegaan. |
| **Anger** | Jengkel, iritasi, agitasi, ketergangguan, kekesalan, kejengkelan, frustrasi, marah, gusar, murka, kebencian, cemooh, dengki, dendam, jijik, muak, penghinaan, iri, cemburu. |
| **Fear** | Alarm, terkejut, takut, ngeri, horor, teror, panik, histeris, kecemasan, kegugupan, ketegangan, gelisah, prihatin, khawatir, kesulitan, ketakutan. |
| **Sad** | Penderitaan, sengsara, sakit, derita, depresi, putus asa, kesuraman, kesedihan, ketidakbahagiaan, duka, nestapa, kecewa, ketidaksenangan, sesal, rasa bersalah, kesendirian, penolakan, ketidakamanan, penghinaan, simpati. |
| **Neutral** | Tidak terdapat makna emosi spesifik yang cukup jelas setelah interpretasi konteks dilakukan. |

## 4.1 Prinsip Penggunaan Referensi

- Kata atau frasa dalam tabel menjadi petunjuk awal untuk mengenali emosi.
- Kemunculan satu kata tidak otomatis menentukan label.
- Sistem harus membaca konteks dan makna keseluruhan ulasan.
- Variasi ejaan, singkatan, slang, dan campuran bahasa harus dipahami berdasarkan konteks.
- Jika tidak ditemukan kata dalam daftar, sistem tetap harus menginterpretasikan kalimat secara keseluruhan.
- Satu ekspresi dapat memiliki makna berbeda dalam konteks berbeda.

## 4.2 Pembedaan Emosi yang Berdekatan

- **Happy dan Love:** Happy menekankan kegembiraan atau kepuasan, sedangkan Love menekankan rasa suka, afeksi, atau ketertarikan terhadap objek.
- **Anger dan Sad:** Anger menunjukkan kejengkelan atau kemarahan, sedangkan Sad menunjukkan kesedihan, kehilangan, atau penyesalan.
- **Fear dan Sad:** Fear berkaitan dengan ancaman atau kekhawatiran, sedangkan Sad berkaitan dengan kesedihan atau kehilangan.
- **Neutral dan Abstention:** Neutral merupakan label emosi, sedangkan abstention merupakan keputusan sistem untuk tidak memberikan prediksi.

# 5. Contextual Interpretation Rules

Klasifikasi harus didasarkan pada makna keseluruhan ulasan, bukan sekadar pencocokan kata. Sistem perlu mempertimbangkan pilihan kata, hubungan antarkalimat, objek yang dibahas, pengalaman pengguna, serta maksud evaluatif atau emosional.

## 5.1 Interpretasi Kontekstual

1. Baca seluruh ulasan sebelum menentukan label.
2. Identifikasi bagian yang menyampaikan penilaian atau pengalaman pengguna.
3. Identifikasi ekspresi emosi eksplisit maupun implisit.
4. Perhatikan negasi, kontras, intensifier, dan hubungan antarkalimat.
5. Tentukan label yang paling mewakili konteks keseluruhan.
6. Pastikan pasangan sentimen dan emosi sesuai dengan Bagian 3.

Kata seperti "bagus", "mudah", atau "membantu" tidak otomatis menghasilkan Positive apabila konteks keseluruhan menunjukkan keluhan atau evaluasi yang berbeda.

## 5.2 Mixed Sentiment

Mixed sentiment terjadi ketika ulasan memuat penilaian positif dan negatif sekaligus.

Aturan:
- Identifikasi seluruh bagian positif dan negatif.
- Perhatikan fokus utama, kesimpulan, atau keluhan yang paling ditekankan pengguna.
- Tentukan satu hasil sentimen yang paling mewakili keseluruhan ulasan.
- Gunakan emosi yang paling sesuai dengan konteks dan pemetaan label.
- Jangan mengeluarkan dua label sentimen.
- Jika dua polaritas sama kuat dan tidak dapat diputuskan secara bertanggung jawab, catat konflik dan pertimbangkan abstention.

Jumlah kata positif atau negatif saja tidak cukup untuk menentukan dominasi.

## 5.3 Mixed Emotion

Mixed emotion terjadi ketika ulasan memuat beberapa ekspresi emosi.

Aturan:
- Identifikasi ekspresi emosi yang muncul.
- Periksa objek, konteks, dan penekanan utama pengguna.
- Pilih satu emosi yang paling mewakili keseluruhan ulasan.
- Pastikan sentimen mengikuti pemetaan pada Bagian 3.
- Jika emosi dominan tidak dapat ditentukan, jangan memilih label secara acak; pertimbangkan abstention.

## 5.4 Sarkasme dan Makna Implisit

- Periksa apakah makna literal bertentangan dengan konteks atau maksud keseluruhan.
- Jangan menganggap suatu kalimat sarkastik hanya karena menggunakan kata yang berlebihan.
- Periksa apakah ungkapan merupakan pujian, kritik, atau sindiran.
- Jika maksud sebenarnya tidak dapat dipastikan, tandai ketidakpastian dan pertimbangkan abstention.

## 5.5 Emosi Implisit

Emosi dapat disampaikan tanpa menyebutkan nama emosi secara langsung. Sistem dapat mempertimbangkan peristiwa, dampak pengalaman, dan makna kalimat. Namun, sistem tidak boleh mengasumsikan emosi hanya berdasarkan peristiwa tanpa bukti tekstual yang memadai.

# 6. Informal Language and Domain Context

## 6.1 Bahasa Informal dan Variasi Penulisan

Ulasan dapat mengandung singkatan, typo, slang, pengulangan huruf, ejaan tidak baku, atau campuran bahasa.

| Bentuk ulasan | Bentuk umum atau makna |
|---|---|
| gk / gak / ga | tidak |
| bgt | banget |
| yg | yang |
| dpt | dapat |
| apk | aplikasi |
| ngebug | mengalami bug |
| ngecrash | mengalami crash |
| terbaikk | terbaik |
| toup | top up |

Aturan:
1. Sistem harus memahami variasi penulisan berdasarkan konteks.
2. Normalisasi dapat digunakan untuk membantu pencarian atau retrieval.
3. Teks asli harus tetap disimpan dan digunakan sebagai sumber evidence.
4. Normalisasi tidak boleh menghilangkan negasi atau ekspresi yang dapat mengubah makna sentimen dan emosi.
5. Sistem tidak boleh menganggap semua slang memiliki makna yang sama tanpa pemeriksaan konteks.

## 6.2 Campuran Bahasa

Ulasan dapat memuat bahasa Indonesia dan Inggris atau bahasa lain. Sistem harus menginterpretasikan makna keseluruhan teks. Evidence yang dipilih harus tetap berupa potongan persis dari teks asli.

## 6.3 Konteks Domain

Domain yang tersedia pada data proyek meliputi General, Game, Finance, Education, dan News.

Domain digunakan sebagai informasi pendukung untuk memahami konteks istilah dan pengalaman pengguna. Contohnya, "error" pada Finance dapat merujuk pada transaksi, sedangkan pada Game dapat merujuk pada gangguan permainan.

Aturan:
- Domain tidak boleh secara otomatis menentukan sentimen atau emosi.
- Bukti utama tetap berasal dari isi ulasan.
- Sistem tidak boleh menggeneralisasi karakteristik suatu domain hanya dari jumlah data yang sedikit.
- Distribusi domain yang tidak seimbang perlu diperhatikan saat mengevaluasi performa.

# 7. Evidence Requirements

Evidence span adalah potongan teks asli yang mendukung label sentimen atau emosi. Evidence harus dapat ditelusuri kembali ke ulasan sumber dan tidak boleh dibuat berdasarkan parafrasa sistem.

## 7.1 Aturan Pemilihan Evidence

1. Evidence harus berasal secara persis dari teks ulasan asli.
2. Evidence harus relevan dengan dimensi yang dituju.
3. `target_label` harus sama dengan label yang dipilih pada dimensi tersebut.
4. Satu ulasan dapat memiliki lebih dari satu evidence span untuk dimensi yang sama.
5. Evidence sentiment dan emotion dapat berasal dari potongan teks yang sama atau berbeda.
6. Satu potongan teks boleh mendukung dua dimensi hanya jika hubungan maknanya memang dapat dijelaskan.
7. Jangan memilih kata yang hanya menyebut objek atau peristiwa jika kata tersebut tidak mendukung label.
8. Jangan memaksakan evidence apabila tidak ditemukan bukti yang memadai.

## 7.2 Format Evidence

| Atribut | Keterangan |
|---|---|
| `review_id` | Identitas ulasan |
| `target_dimension` | `Sentiment` atau `Emotion` |
| `target_label` | Label yang didukung |
| `evidence_text` | Potongan teks asli |
| `start_char` | Posisi karakter awal |
| `end_char` | Posisi karakter setelah karakter terakhir |
| `evidence_type` | `Explicit` atau `Implicit` |

Posisi karakter menggunakan zero-based indexing dan `end_char` bersifat end-exclusive. Spasi dan tanda baca dihitung sebagai karakter. Posisi harus dihitung terhadap teks asli yang sama persis dengan sumber ulasan.

## 7.3 Explicit dan Implicit Evidence

- **Explicit:** bukti menyatakan penilaian atau emosi secara langsung, misalnya "aplikasinya bagus", "saya senang", atau "saya marah".
- **Implicit:** bukti tidak menyebutkan penilaian atau emosi secara langsung, tetapi konteks teks secara wajar mendukung interpretasi tersebut, misalnya "sudah mencoba berkali-kali tetapi tetap tidak bisa masuk" sebagai indikasi pengalaman negatif.

Implicit evidence harus digunakan secara hati-hati. Jangan menyimpulkan emosi spesifik apabila teks hanya menunjukkan adanya masalah tanpa mengungkapkan emosi yang jelas.

## 7.4 Evidence yang Tidak Memadai

Jika bukti tidak cukup:
- Jangan membuat atau memperluas evidence dengan kata-kata yang tidak ada dalam ulasan.
- Evidence untuk dimensi terkait dapat dikosongkan.
- Catat status `Insufficient` dan jelaskan penyebabnya pada catatan.
- Ketiadaan evidence emosi tidak otomatis berarti sentimen harus Neutral.
- Ketiadaan evidence yang jelas tidak otomatis berarti sistem harus abstain; keputusan bergantung pada apakah label masih dapat ditentukan secara bertanggung jawab.

## 7.5 Pemeriksaan Teknis Evidence

Sebelum output digunakan:
- Pastikan `evidence_text` merupakan substring persis dari teks asli.
- Pastikan rentang `start_char` dan `end_char` menunjuk substring yang sama.
- Pastikan target dimension dan target label sesuai dengan hasil klasifikasi.
- Pastikan tidak ada evidence yang dihasilkan dari parafrasa.

# 8. Rationale and Output Requirements

Setiap hasil klasifikasi harus dapat dijelaskan dan ditelusuri.

## 8.1 Rationale

Rationale merupakan penjelasan singkat mengenai alasan sistem memilih label. Rationale harus:
- Mengacu pada isi ulasan dan evidence yang tersedia.
- Menjelaskan hubungan antara bukti dan label.
- Tidak memperkenalkan informasi yang tidak terdapat dalam ulasan.
- Tidak sekadar mengulang nama label.

## 8.2 Format Output Minimum

| Field | Isi |
|---|---|
| `review_id` | ID ulasan |
| `sentiment_label` | Positive, Negative, Neutral, atau null jika abstain pada dimensi tersebut |
| `emotion_label` | Happy, Love, Anger, Fear, Sad, Neutral, atau null jika abstain pada dimensi tersebut |
| `confidence` | Skor atau tingkat keyakinan yang telah didefinisikan |
| `evidence` | Daftar evidence span per dimensi |
| `rationale` | Penjelasan keputusan |
| `evidence_status` | Sufficient atau Insufficient |
| `abstain` | Status keputusan abstention |
| `abstain_reason` | Alasan jika abstain |
| `policy_version` | Versi Label Policy yang digunakan |

Jika sistem abstain, label yang tidak dapat dipastikan harus ditandai secara eksplisit, bukan diganti dengan Neutral. Sistem juga harus menjelaskan apakah abstention berlaku untuk satu dimensi atau seluruh klasifikasi.

# 9. Confidence and Abstention Rules

## 9.1 Confidence

Confidence menggambarkan tingkat keyakinan sistem terhadap prediksi. Confidence tidak boleh dianggap sebagai probabilitas yang terkalibrasi sebelum melalui proses kalibrasi.

Penilaian confidence mempertimbangkan:
- Kejelasan makna ulasan.
- Kecocokan label dengan konteks.
- Konsistensi label sentimen dan emosi.
- Kesesuaian evidence dengan label.
- Kecukupan informasi hasil retrieval.
- Tingkat ambiguitas atau pertentangan makna.

Jika menggunakan skor numerik, metode perhitungan dan kalibrasinya harus didokumentasikan.

## 9.2 Abstention

Abstention adalah keputusan sistem untuk tidak memberikan prediksi pada dimensi yang tidak dapat ditentukan secara bertanggung jawab.

Abstention dapat dipertimbangkan apabila:
1. Ulasan terlalu ambigu.
2. Bukti tidak memadai untuk mendukung label.
3. Terdapat pertentangan makna yang tidak dapat diselesaikan.
4. Sistem tidak dapat menentukan emosi dominan pada ulasan campuran.
5. Hasil retrieval tidak menyediakan kebijakan atau bukti pendukung yang cukup untuk keputusan yang memerlukannya.
6. Confidence berada di bawah threshold yang ditentukan melalui validation set.

## 9.3 Perbedaan Neutral, Insufficient Evidence, dan Abstention

| Konsep | Makna |
|---|---|
| Neutral | Label klasifikasi ketika polaritas atau emosi spesifik tidak teridentifikasi setelah konteks diperiksa. |
| Insufficient Evidence | Status bahwa bukti tekstual tidak cukup mendukung label atau evidence yang diminta. |
| Abstention | Keputusan sistem untuk tidak memberikan prediksi karena ketidakpastian atau bukti yang tidak memadai. |

Ketiganya tidak boleh digunakan secara bergantian.

## 9.4 Threshold

Threshold confidence tidak ditetapkan secara arbitrer. Nilainya harus dipilih melalui eksperimen pada validation set sebanyak 60 data. Pemilihan threshold dan dampaknya terhadap kualitas prediksi serta tingkat abstention harus didokumentasikan. Test set tidak boleh digunakan untuk memilih threshold.

# 10. Examples and Decision Guidelines

Contoh pada bagian ini merupakan ilustrasi penerapan aturan. Contoh yang disebut berasal dari train mengikuti label yang tercatat pada file train; label tersebut tidak dianggap sebagai anotasi ulang atau adjudikasi baru. Contoh ilustratif diberi penanda secara eksplisit.

## 10.1 Positive – Happy

**Contoh train, ID C_04263**

> Bagus aku senang sekali. Tapi tolong d tambah rute rute yg baru lagi ...

Label pada train:
- Sentiment: Positive
- Emotion: Happy

Evidence yang dapat mendukung:
- Sentiment: `Bagus`
- Emotion: `senang sekali`

Rationale: Ulasan memuat penilaian positif dan ekspresi senang secara eksplisit. Saran tambahan fitur tidak menghapus penilaian positif yang tercatat pada dataset.

## 10.2 Positive – Love

**Contoh train, ID C_08860**

> Aplikasi nya bagus banget, aku suka deh sama aplikasi nya.

Label pada train:
- Sentiment: Positive
- Emotion: Love

Evidence:
- Sentiment: `bagus banget`
- Emotion: `aku suka deh sama aplikasi nya`

Rationale: Pengguna menyampaikan penilaian baik dan rasa suka terhadap aplikasi.

## 10.3 Negative – Anger

**Contoh train, ID C_01213**

> Jujur, saya kesal main game ini!! Setiap main, tidak pernah sampai selesai!!

Label pada train:
- Sentiment: Negative
- Emotion: Anger

Evidence:
- Sentiment: `tidak pernah sampai selesai`
- Emotion: `saya kesal`

Rationale: Ulasan menyampaikan pengalaman negatif dan kekesalan secara eksplisit.

## 10.4 Negative – Sad

**Contoh train, ID C_20253**

Ulasan menceritakan bahwa pengguna sebelumnya sering bermain game, tetapi kemudian terpaksa meninggalkannya karena perangkat tidak lagi memenuhi persyaratan versi aplikasi.

Label pada train:
- Sentiment: Negative
- Emotion: Sad

Evidence harus dipilih dari bagian yang benar-benar mendukung pengalaman kehilangan atau perpisahan, bukan hanya dari informasi versi Android.

Rationale: Konteks ulasan menunjukkan pengalaman kehilangan terhadap game yang sebelumnya sering dimainkan.

## 10.5 Negative – Fear

**Contoh ilustratif:**

> Saya khawatir data rekening saya bisa disalahgunakan.

Label ilustratif:
- Sentiment: Negative
- Emotion: Fear

Evidence:
- Sentiment: `khawatir data rekening saya bisa disalahgunakan`
- Emotion: `khawatir`

Rationale: Ulasan menunjukkan kekhawatiran terhadap kemungkinan penyalahgunaan data.

## 10.6 Neutral – Neutral

**Contoh train, ID C_18094**

> gbs konek?

Label pada train:
- Sentiment: Neutral
- Emotion: Neutral

Evidence:
- Tidak perlu memaksakan evidence emosi.
- Jika pertanyaan tidak mengandung evaluasi yang jelas, bukti sentimen juga dapat dinilai tidak memadai.

Rationale: Ulasan berupa pertanyaan singkat mengenai koneksi dan tidak menunjukkan ekspresi emosi spesifik.

## 10.7 Mixed Sentiment

**Contoh train, ID C_18080**

Ulasan memuat apresiasi terhadap game, tetapi juga keluhan mengenai loading map yang mengalami bug dan crash.

Label pada train:
- Sentiment: Negative
- Emotion: Sad

Aturan penerapan:
- Catat bagian positif dan negatif sebagai kandidat evidence sentimen apabila masing-masing memang mendukung maknanya.
- Tentukan satu hasil akhir sesuai konteks keseluruhan dan skema label.
- Jangan mengubah label emosi menjadi Anger hanya karena terdapat keluhan teknis; ikuti label sumber dan lakukan interpretasi berdasarkan konteks.

Rationale: Contoh ini menunjukkan bahwa satu ulasan dapat memuat ekspresi positif dan negatif, sementara dataset menetapkan satu pasangan label.

## 10.8 Insufficient Evidence

**Contoh ilustratif:**

> Versi 2.5 sudah tersedia.

Jika kalimat hanya berupa informasi dan tidak mengandung evaluasi atau emosi, Neutral–Neutral dapat digunakan. Evidence emosi tidak perlu dipaksakan.

## 10.9 Contoh Abstention

**Contoh ilustratif:**

> Ya begitulah, luar biasa sekali.

Jika konteks tidak tersedia dan ungkapan tersebut dapat bermakna pujian maupun sarkasme, sistem dapat abstain karena maksud sebenarnya tidak dapat dipastikan.

Rationale: Makna evaluatif tidak dapat dipastikan hanya dari teks yang tersedia.

# 11. Policy Governance and Application Rules

## 11.1 Penggunaan dalam Retrieval Corpus

Label Policy menjadi dokumen kebijakan yang diindeks ke dalam Retrieval Corpus. Dokumen perlu mempertahankan struktur heading, versi kebijakan, isi aturan, dan referensi sumber agar bagian yang relevan dapat ditemukan kembali.

Metadata minimum:
- `document_id`
- `document_type` = `label_policy`
- `policy_version`
- `section_id`
- `section_title`
- `source_reference`
- `effective_status`

## 11.2 Retrieval and Decision Process

Alur penggunaan kebijakan:
1. Sistem menerima ulasan.
2. Sistem mengidentifikasi kebutuhan klasifikasi.
3. Sistem mengambil bagian Label Policy dan contoh relevan dari Retrieval Corpus.
4. Sistem menginterpretasikan ulasan berdasarkan konteks.
5. Sistem menentukan emosi dan sentimen sesuai aturan pemetaan.
6. Sistem mengekstraksi evidence span dari teks asli.
7. Sistem memeriksa kecocokan evidence dan label.
8. Sistem menilai confidence dan kecukupan bukti.
9. Sistem memberikan prediksi atau abstention.
10. Sistem menyertakan rationale dan versi kebijakan.

## 11.3 Policy Compliance

Sistem harus:
- Menggunakan label yang telah ditetapkan.
- Menghasilkan satu label per dimensi jika tidak abstain.
- Mematuhi pemetaan sentimen dan emosi dataset.
- Tidak mengarang evidence span.
- Mempertahankan teks asli sebagai sumber evidence.
- Membedakan Neutral, Insufficient Evidence, dan abstention.
- Tidak menggunakan label gold test sebagai sumber pengetahuan retrieval atau bahan penyempurnaan kebijakan.
- Menyertakan versi kebijakan yang digunakan.

## 11.4 Data Separation and Leakage Prevention

- Dokumen kebijakan dan contoh ulasan dalam corpus harus bersumber dari train atau referensi metodologis yang diizinkan.
- Label gold dari 100 data test tidak boleh dimasukkan ke Retrieval Corpus.
- Test set tidak digunakan untuk menyusun atau mengubah aturan kebijakan.
- Validation set digunakan untuk memilih konfigurasi, menguji threshold, dan menyempurnakan sistem sebelum evaluasi final.
- Perubahan kebijakan harus dicatat dan dibekukan sebelum evaluasi test final.

## 11.5 Limitations

Kebijakan ini memiliki keterbatasan:
- Data train hanya berisi 300 ulasan sehingga belum mencakup seluruh variasi bahasa dan konteks.
- Kategori Love memiliki representasi yang sangat terbatas.
- Interpretasi sarkasme dan emosi implisit dapat bersifat ambigu.
- Jumlah data antar-domain tidak seimbang.
- Confidence memerlukan kalibrasi empiris.
- Evidence span memerlukan pemeriksaan kesesuaian terhadap teks asli.
- Label dataset merupakan anotasi sumber dan tidak otomatis membuktikan bahwa setiap keputusan label bebas dari ambiguitas.

## 11.6 Version Control

Setiap perubahan terhadap definisi label, aturan keputusan, contoh, atau mekanisme abstention harus dicatat dalam versi kebijakan berikutnya. Perubahan tidak boleh didasarkan pada hasil evaluasi test set.

| Versi | Status | Keterangan |
|---|---|---|
| 1.0 | Draft tervalidasi | Versi awal berdasarkan jurnal, guideline proyek, dan 300 data train. |

## 11.7 Final Policy Statement

Sistem Evidence-Aware Sentiment & Emotion harus mengklasifikasikan ulasan dengan mempertimbangkan definisi label, pemetaan sentimen dan emosi, konteks keseluruhan, serta bukti tekstual yang mendukung keputusan. Setiap evidence harus dapat ditelusuri kembali ke teks asli. Sistem harus membedakan label Neutral dari status Insufficient Evidence dan keputusan abstention. Apabila bukti atau konteks tidak cukup untuk menghasilkan keputusan yang dapat dipertanggungjawabkan, sistem harus menyatakan ketidakpastian atau melakukan abstention daripada mengarang label maupun evidence.

---

# References

Riccosan, & Saputra, K. E. (2023). *Multilabel multiclass sentiment and emotion dataset from Indonesian mobile application review*. Data in Brief, 50, 109576. https://doi.org/10.1016/j.dib.2023.109576

Project internal reference: Annotation Guideline Fase 2 — Evidence-Aware Sentiment & Emotion.

Project dataset: `train.csv` — 300 ulasan dengan atribut `content_id`, `content`, `Sentiment`, `Emotion`, dan `domain`.

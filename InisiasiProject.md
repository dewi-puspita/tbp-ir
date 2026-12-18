**IR \- TBP**

| Use Case | Masalah | Output Minimum | Metrik |
| ----- | ----- | ----- | ----- |
| Evidence-Aware Sentiment & Emotion | Sentimen dan emosi teks bahasa indonesia Informal/campur bahasa Ambiguous/multi-label Domain drift Gunakan retrieval label policy dan contoh berizin dari train split. | Label set Skor/ketidakpastian terkalibrasi jika tersedia Rationale berbukti span teks Guideline version Abstain | Macro F1. Per-class/multilabel F1 Evidence Support |

**Paper:**  
Riccosan, & Saputra, K. E. (2023). Multilabel multiclass sentiment and emotion dataset from indonesian mobile application review. Data in brief, 50, 109576\. [https\://doi.org/10.1016/j.dib.2023.109576](https://doi.org/10.1016/j.dib.2023.109576)  
**Github:** [https\://github.com/Ricco48/Multilabel-Sentiment-and-Emotion-Dataset-from-Indonesian-Mobile-Application-Review.git](https://github.com/Ricco48/Multilabel-Sentiment-and-Emotion-Dataset-from-Indonesian-Mobile-Application-Review.git)   
**Dataset:**  
[https\://drive.google.com/drive/folders/18hDjcrE\_KtLad7n9U57-krlo2HzZwxqK?usp=sharing](https://drive.google.com/drive/folders/18hDjcrE_KtLad7n9U57-krlo2HzZwxqK?usp=sharing)

**Rancangan:**

1. Dataset  
* 460 data dipilih (dibagi rata berdasarkan sentimen dan emosi)  
- 300 data sebagai train, 60 data sebagai validasi, 100 data sebagai anotasi evidence  
- Pemilihan data memperhatikan distribusi kelas sentiment dan emotion agar setiap kelas terwakili  
* Skema label  
- Sentiment: Positive, Negative, Neutral  
- Emotion: Happy, Love, Anger, Fear, Sad, Neutral  
2. Anotasi  
* Buat kolom baru untuk anotasi evidence aware (100 data)  
- Anotasi independen 3 orang (blind annotation)  
- Menggunakan Agreement Fleiss Kappa untuk mengukur agreement antar 3 orang  
- Kalau ada disagreement nanti dilakukan adjudication  
* Buat kolom baru untuk anotasi domain drift → blom fix yah masih nanya 

  (buat masalah domain drift)

3. LLM  
   Pilih LLM nya mau apa, nanti di evaluasi? Kalo sekiranya kurang ada perbaikan prompt atau ganti ke model yang lebih josjis  → one shot wae po? → urip kok gacha terus → loh kalo gacha malah bagus om, pengalaman pribadi → gacha jam 2 pagi josjis pilihan terbaik  
   


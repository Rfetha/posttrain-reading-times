# CLAUDE.md

## Proje

**F1:** SFT → DPO → RLVR post-training aşamalarının LLM surprisal'ı ile insan okuma süresi tahmini (PPP / $\Delta\text{LogLik}$) üzerindeki etkisini aşama bazında ölçen araştırma projesi. Hedef: **CogSci 2027** (1 Şubat 2027, 6 sayfa, çift kör) → uzun versiyon **TACL**.

## Dokümanlar

- Araştırma sorusu, H1–H3 hipotezleri, yöntem kalkanı, haftalık iş paketleri (WP1.1–WP8.3), karar kapıları, literatür taraması ve gönderim sırası → [docs/f1-arastirma-gundemi.md](docs/f1-arastirma-gundemi.md)

## Roller

- **F:** Checkpoint boru hattı, surprisal ve sonraki-token entropisi çıkarımı, LME/CV, temperature scaling.
- **E:** Okuma ölçütü ve temizlik kuralları, dilbilimsel/yapı bazlı analiz, psikodilbilimsel yorum.

## Ortam ve Komutlar

- Python ortamı: `/home/ersoy/code/global_venv`. Yeni `.venv` oluşturma; eksik veya ek paket gerekirse önce geliştiriciye sor.
- Birincil GPU ortamı: **Google AI Pro + `google-colab-cli`** (`/home/ersoy/code/global_venv/bin/colab`: L4 24 GB / A100 40–80 GB VRAM, tam `bf16`; `colab new --gpu L4` / `A100`, `colab exec` / `colab run`, `colab download`, iş bitiminde `colab stop`).
- Yerel GPU: RTX 5070 Ti Laptop (12 GB VRAM) — geliştirme, birim testleri ve küçük pilotlar için. 7B `bf16` ağırlıkları ~14 GB tutar; kuantizasyon surprisal/logit dağılımını kaydırabileceği için karar almadan kuantize etme.

```bash
/home/ersoy/code/global_venv/bin/pytest          # varsayılan: slow ve gpu testleri hariç
/home/ersoy/code/global_venv/bin/pytest -m ""    # slow ve gpu dahil tüm testler
/home/ersoy/code/global_venv/bin/ruff check .
/home/ersoy/code/global_venv/bin/mypy
```

## Deney Değişmezleri

- `log_softmax` daima `float32` hesaplanır.
- Kayan pencere: `max_len=2048, stride=512`; yalnız örtüşmeyen token olasılıkları alınır.
- Alt-kelime → kelime birleştirmede boşluk ön eki tüm modellerde aynı kuralla toplanır; noktalama kelime surprisal'ına katılmaz (Kiegeland vd., ACL 2026).
- Sonraki-token entropisi $H(P)$: ana ölçüt kelimenin ilk alt-token'ı, duyarlılık kontrolü alt-token ortalamasıdır.
- Çift kör hijyen: makale, ek, figür ve anonim kod çıktılarında yazar adı, kurum, GitHub/HF kullanıcı adı yer almaz.

## Veri, Çıktı ve Süreç

- Göz takibi korpusları (Dundee, Provo, GECO, MECO) ve büyük çıktılar `data/` ve `outputs/` altında tutulur (git-dışı).
- Evrensel kodlama metodolojisi ve skill akışı `dev-home` üzerinden gelir; ORKIKS Board, kart ve dal kuralları bu repoda geçmez.

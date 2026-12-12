# CLAUDE.md

## Proje

**F1:** SFT → DPO → RLVR post-training aşamalarının LLM surprisal'ı ile insan okuma süresi tahmini (PPP / $\Delta\text{LogLik}$) üzerindeki etkisini aşama bazında ölçen araştırma projesi. Hedef: **CogSci 2027** (1 Şubat 2027, 6 sayfa, çift kör) → uzun versiyon **TACL**.

## Dokümanlar

- Hedef ↔ makalenin güncel hali, kalan işler (Wave 2 kapanışı → Wave pre-3 → Wave 3 → v1.x), H1–H3 ve yöntem kalkanı, önceden kilitli replikasyon (Kilit 1/2), kararlar ve literatür (biten haftalık plan arşivde: `docs/archive/2026-12-12-research-plan-pre-restructure.md`) → [docs/research-plan.md](docs/research-plan.md)
- Wave 2 (Faz 3–4: LME/CV, $T^*$/$T_{\text{eq}}$, `spaCy` & gold UD) tasarım dokümanı (arşiv) → [docs/archive/2026-12-10-f1-wave2-design.md](docs/archive/2026-12-10-f1-wave2-design.md)
- Projenin sıfırdan bugüne durumu, bulgular, kilitli kararlar ve açık sorular → [docs/notes/project-status.md](docs/notes/project-status.md)
- Wave 2 (Faz 3–4) uygulama planı (arşiv) → [docs/archive/2026-12-10-f1-wave2-implementation.md](docs/archive/2026-12-10-f1-wave2-implementation.md)
- Faz 1–2 veri şeması, token hizalama ve çıkarım sözleşmesi (Wave 1 arşivlenmiş referans) → [docs/archive/2026-12-09-f1-faz1-2-design.md](docs/archive/2026-12-09-f1-faz1-2-design.md)
- Faz 1–2 görev kontrol listesi (Wave 1 arşivlenmiş referans) → [docs/archive/2026-12-09-f1-faz1-2-implementation.md](docs/archive/2026-12-09-f1-faz1-2-implementation.md)
- Etki büyüklüğü literatür karşılaştırması ve hakem itirazı listesi (makale yazımında) → [docs/notes/effect-size-literature.md](docs/notes/effect-size-literature.md); TACL/ARR/CogSci mekan kuralları (TACL gönderiminden önce) → [docs/notes/tacl-venue-rules.md](docs/notes/tacl-venue-rules.md)
- Wave bazlı bilimsel analiz ve çıkarım notları (`docs/notes/`) → [docs/notes/wave1-findings.md](docs/notes/wave1-findings.md)
- F1 → F4/F3/F5 araştırma köprüleri ve ortak omurga kararları (aşama ötesi tasarım veya ortak omurga kararlarında) → [/home/ersoy/code/fikir/Bilissel-ve-Pedagojik-LLM-Post-Training-Arastirma-Gundemi.md](/home/ersoy/code/fikir/Bilissel-ve-Pedagojik-LLM-Post-Training-Arastirma-Gundemi.md)

## Roller

- **F (ana yürütücü):** Araştırmanın sahibi; checkpoint boru hattı, surprisal/$H(P)$ çıkarımı, okuma ölçütü/temizlik, LME/CV, temperature scaling, dilbilimsel analiz ve yazımın tamamını uçtan uca yürütür.
- **E (opsiyonel dilbilim danışmanı):** Dilbilim ve hesaplamalı dilbilim (computational linguistics) alanında uzman danışman; gerektiğinde dilbilimsel kararlar, yapı bazlı analiz ve psikodilbilimsel yorum için danışılır, duruma göre opsiyonel olarak dahil olabilir (şu an kesin aktif katılımcı değildir; akış E'ye bloklanmaz).

## Ortam ve Komutlar

- Python ortamı: yalnızca mevcut `/home/ersoy/code/global_venv` ortamını kullan; ek paket gerekirse kurmadan önce geliştiriciye sor.
- Birincil uzak GPU: **Modal** (`--backend modal --gpu auto`, `L4`/`A100`, tam `bf16`; `~/.cache/huggingface/token` maskeli secret olarak aktarılır). İkincil yedek: **Google Colab** (`--backend colab`, `google-colab-cli`; iş bitiminde `colab stop` çalıştır).
- Yerel GPU: RTX 5070 Ti Laptop (12 GB VRAM) — geliştirme, birim testleri ve küçük pilotlar için. 7B `bf16` ağırlıkları ~14 GB tutar; karar almadan kuantize etme, tam `bf16` için uzak GPU kullan.

```bash
/home/ersoy/code/global_venv/bin/pytest          # varsayılan: slow ve gpu testleri hariç
/home/ersoy/code/global_venv/bin/pytest -m ""    # slow ve gpu dahil tüm testler
/home/ersoy/code/global_venv/bin/ruff check . scripts
/home/ersoy/code/global_venv/bin/mypy
/home/ersoy/code/global_venv/bin/mypy scripts
```

## Deney Değişmezleri

- `log_softmax` daima `float32` hesaplanır.
- Kayan pencere: `max_len=2048, stride=512`; yalnız örtüşmeyen token olasılıkları alınır.
- Alt-kelime → kelime birleştirmede boşluk ön eki tüm modellerde aynı kuralla toplanır; noktalama kelime surprisal'ına katılmaz (Kiegeland vd., ACL 2026).
- Sonraki-token entropisi $H(P)$: ana ölçüt kelimenin ilk alt-token'ı, duyarlılık kontrolü alt-token ortalamasıdır.
- Kilitli WP1.4 protokolü: **`--prompt-mode raw`** tüm ailelerde tek tiptir (OLMo: `BOS_TOKEN_ID = 100257`; Tülu/Llama replikasyonu: `128000`) (`minimal_chat` yalnızca Provo duyarlılık kontrolü olarak tutulur).
- Çift kör hijyen: çıktı, figür, manifest ve makale taslaklarını anonim tut; yazar adı, kurum, GitHub/HF/Modal kullanıcı adı veya kişisel yol (home dizini) yer almaz.

## Veri, Çıktı ve Süreç

- Aktif 4 açık korpus: `provo`, `geco`, `meco_en` (`eye_tracking`) ve `natural_stories` (`spr`, özetlerde ayrı raporlanır); `dundee` 72s kuralıyla opsiyonel adaptör olarak `data/raw/dundee/` altında hazırdır. Replikasyon korpusu `onestop` (Ordinary Reading, 180 okur; makale anahtarı `b<batch>a<article_id>`) yalnız `data/processed/onestop_*` + `replication_manifest.json` yazar; replikasyon çıktıları `outputs/replication/` altındadır. `data/` ve `outputs/` git-dışıdır.
- Evrensel kodlama metodolojisi ve skill akışı `dev-home` üzerinden gelir; ORKIKS Board, kart ve dal kuralları bu repoda geçmez.

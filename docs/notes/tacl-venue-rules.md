# TACL, ARR ve CogSci Mekan Kuralları (Birincil Kaynak Doğrulaması)

> **Bu doküman nedir?** CogSci 2027 (Makale 1) → TACL uzun versiyonu yolundaki mekan kurallarının birincil kaynaklardan doğrulanmış özeti. Kaynaklar: TACL resmi sitesi (`transacl.org`), ARR çağrı sayfası (`aclrollingreview.org`) ve CogSci Derneği 2027 gönderim sayfaları. Her madde kaynak URL'si, erişim tarihi ve kısa alıntı taşır; bulunamayan şey "Doğrulanamayanlar"da yazılır. Kurallar sık değişir (TACL, Kasım–Aralık 2026'da üç kural yayımladı); gönderimden önce yeniden kontrol edilir.
>
> **Erişim tarihi (tümü):** 12 Aralık 2026. **Durum:** yalnız okuma/araştırma; makale kararı değildir.

---

## 1. "9 aylık kural" var mı? (Evet, ama CogSci ile ilgisi yok)

Kural gerçek ve **yakın zamanda sıkılaştırıldı**. Konusu: ACL ailesine (ARR dahil) gönderilmiş bir çalışmanın sonradan TACL'e gönderilmesi.

- TACL gönderim sayfası: ACL, AACL, EACL, NAACL, EMNLP veya ARR'ye gönderilen/oradan reddedilen makaleler gönderim tarihinden başlayan **9 ay** TACL'e uygun değildir; ARR için 9 ay, ARR'ye gönderildiği ayın başında başlar. ARR'de hakem-loto ile elenen ve masa başı reddedilen makaleler de kapsanır. Kaynak: <https://transacl.org/index.php/tacl/about/submissions>.
- 4 Kasım 2026 duyurusu: makale ARR vb. gönderiminden sonra "cannot be considered by TACL until 9 months after the ARR (etc) submission". Eski kural (`reviewing` sonrası 9 ay) gönderim tarihine çekildi. Gerekçe: "TACL is not a "backup" venue for such papers." Kaynak: <https://transacl.org/index.php/tacl/announcement/view/125>.
- 24 Ağustos 2017 duyurusu (kuralın kökeni): ACL/EACL/NAACL/EMNLP'de değerlendirilen makale 9 ay TACL'e uygun değil; "büyük ölçüde yeniden yazıldı" istisnası kaldırıldı. Kaynak: <https://transacl.org/index.php/tacl/announcement/view/32>.

**Yönü.** Kısıtlama "ARR/ACL-ailesi → TACL" yönünde 9 aydır. Bizim yol (CogSci → TACL) bu kuralı **tetiklemez**. Tetikleyen senaryo: aynı çalışmayı önce ARR/EMNLP/ACL'e göndermek, sonra 9 ay dolmadan TACL'e göndermek.

Eşzamanlı gönderim ayrı kuraldır: ARR, TACL'i adıyla sayarak paralel gönderimi yasaklar: "ARR will not consider any paper that is under review in a journal or another conference at the time of submission"; "must not be submitted elsewhere during the ARR review period". İhlal: masa başı ret. Kaynak: <https://aclrollingreview.org/cfp>. TACL de aynı yönde: "TACL does not allow dual submissions".

## 2. CogSci bildirisi TACL için "önceden yayımlanmış" sayılır mı?

**CogSci tarafı (açık).** CogSci 2027 sayfası: "The proceedings volume is not considered archival" (dergiye gönderim bakımından). Bildiriler CC-BY çevrimiçi yayımlanır; kabul edilenler camera-ready'de yalnız özet (abstract-only) seçebilir. Eski FAQ aynı ilkeyi veriyor ve uzatılmış dergi makalesi için tipik olarak "at least 30% additional material" ekleme beklentisini yazıyor. CogSci ayrıca üst üste binen yayımlanmış makaleyi kabul etmez; bu, CogSci'nin kendi gönderimi içindir. Kaynaklar: <https://cognitivesciencesociety.org/submissions/> ve <https://cognitivesciencesociety.org/?p=217565>.

**TACL tarafı (doğrudan hüküm yok).** TACL şunu yazar: "The submission has not been previously published". Arşivsel olmayan örnekler olarak yalnız şunları sayar: arXiv gibi ön baskı sunucuları ve arşivsel ilan edilmemiş ACL-ilişkili workshop izleri; "Questions about whether a venue other than those listed above can be considered non-archival must be cleared" (listelenmeyen mekan için onay gerekir). Kaynak: <https://transacl.org/index.php/tacl/about/submissions>. **CogSci TACL'in listesinde yok.** CogSci'nin kendi beyanı ("not archival") güçlü dayanaktır, ama TACL'in kabul ettiği yazılı bir hüküm bulunamadı; bu yüzden TACL editörlerinden gönderim öncesi yazılı onay istenmeli (§5).

**Uzatılmış sürüm.** TACL'de "konferans makalesinin dergi versiyonu" için yüzde/yenilik eşiği ya da önceki sürüme atıf zorunluluğu veren bir hüküm **bulunamadı**. Yalnız dolaylı: arşivsel olmayan sürüm "Comments to the Editor" alanında bildirilir (mekân/sunucu adı, başlık, URL, tarih) ve gönderimin kendisi o sürüme atıf yapmaz (§3).

## 3. TACL gönderim takvimi ve biçimi

| Konu | Kural | Kaynak |
|---|---|---|
| Pencere | Her ayın 1'i, 23:59 Honolulu saati; "The next submission deadline for TACL is the first (1st) of the next month" | gönderim sayfası |
| 2027 tarihleri | Sayfada 2027 tarihi yok; kural "ayın 1'i" olduğundan 1 Mart 2027 çıkarımdır, ilan edilmiş tarih değil | çıkarım |
| Uzunluk (7 Ara 2026 duyurusu) | En az 7, ilk gönderimde en çok 10 sayfa; yeniden gönderim/final en çok 12; kaynakça ve ek hariç | gönderim sayfası; `announcement/view/127` |
| Gönderim sıklığı (9 Kas 2026) | Birinci yazar başına her 3 ayda **tek** yeni gönderim; davetli yeniden gönderim, Action Editor ve Standing Reviewer Team üyeleri muaf | `announcement/view/126` |
| Anonimlik | Yazar adı, kurum, tanımlayıcı teşekkür yok; kendine atıf üçüncü şahıs | gönderim sayfası |
| arXiv/ön baskı | "Preprint servers such as arXiv.org" arşivsel sayılmaz; Comments to the Editor'da bildirilir; gönderim ona atıf yapmaz | gönderim sayfası |
| Hakem süresi | Sayfalarda **bulunamadı**; 9 Tem 2026 duyurusu yalnız "some papers may experience delays" der | duyuru listesi |

Anonimlik notu: TACL arXiv'i yasaklamıyor, ama gönderimin içinde gizliliği bozan iz bırakmamak ve bildirimi yapmak gerekir. CogSci de anonim olmayan ön baskıya izin verir; yalnız gönderim ile karar arasında geniş duyurmaktan kaçınılmasını ister (CogSci sayfası). CogSci gönderimi TACL anonimliğini kendiliğinden bozmaz; bozan, CogSci/arXiv metnine TACL gönderiminden atıf yapmaktır.

## 4. TACL ↔ ARR/ACL/EMNLP ilişkisi

- **Sunum.** TACL makaleleri ACL/EMNLP/EACL'de sunulabilir; TACL bunu duyurularla yürütür (ör. 17 Ağu 2026: EMNLP 2026 sunum uygunluğu; 20 Eki 2026: EACL 2027). Uygunluk koşulları (karar tarihi eşikleri) her konferans için ayrı duyurulur; genel kural metni bulunamadı. Kaynak: <https://transacl.org/index.php/tacl/announcement>.
- **ARR'ye eşzamanlı gönderim: yasak** (§1; ARR çağrısı TACL'i adıyla sayar). ARR sonrası: meta-review çıktıktan sonra makale "no longer considered under review" ve başka yere gönderilebilir (ARR çağrısı); ama TACL'e **gönderim tarihinden 9 ay** kuralı yine geçerlidir (§1). ARR'de "even one review" sonrası makale çekilip yeni gönderim gibi sunulamaz.
- **TACL → ARR yönü:** TACL değerlendirmesi sürerken ARR gönderimi yasak (ARR: başka dergide değerlendirmede olan makale kabul edilmez). TACL kararından sonra serbest.
- **Arşivsel workshop:** kendini arşivsel ilan eden ACL-ilişkili workshop izleri TACL için arşivsel sayılır; oradan TACL'e yeniden gönderilemez (18 Eyl 2018, `announcement/view/48`).

## 5. Bizim için sonuç (öneri; karar F'nin)

**Güvenli sıra:** CogSci (1 Şub 2027) → (isteğe bağlı) arXiv → TACL (1 Mart 2027 veya sonraki ayın 1'i) → TACL kararından sonra, gerekirse ARR/EMNLP.

1. **ARR/ACL/EMNLP'ye hiçbir sürüm göndermeyin** TACL gönderimine kadar; yoksa TACL'e 9 ay kapanır (4 Kas 2026 kuralı gönderimden başlatıyor). `research-plan.md`'deki "CogSci → TACL → ARR/EMNLP veya CoNLL" sırası bununla uyumlu.
2. **TACL önce, ARR sonra.** TACL değerlendirmesi sürerken ARR'ye gönderme.
3. **Yazılı doğrulama.** TACL editörlerinden (gönderim öncesi) CogSci bildirisinin arşivsel olmadığının onayını isteyin; bildiri "not archival" beyanı CogSci kaynağında açık, TACL listesinde yok.
4. **Bildirim.** CogSci bildirisini ve varsa arXiv sürümünü TACL "Comments to the Editor" alanında bildirin; gönderim metni onlara atıf yapmasın, anonim kalsın. İsteğe bağlı: CogSci camera-ready'de "abstract-only" seçmek örtüşme riskini daha da azaltır.
5. **Genişleme.** TACL minimum 7 sayfa; F1-T1+F1-T2+F1-T3 kapsamı (research-plan) yeterli yenilik taşır. CogSci'nin kendi "≥%30 ek materyal" beklentisi iyi bir iç ölçüt olarak kullanılabilir, ama TACL'de bağlayıcı değildir.
6. **Üç ay kuralı.** Birinci yazar olarak 3 ay içinde başka bir yeni TACL gönderimi yapılmamalı.

**F'ye ait kararlar:** (a) arXiv'e koyma ve zamanı; (b) CogSci camera-ready'de tam metin mi abstract-only mi; (c) TACL gönderim ayı (1 Mart 2027 vs sonrası; Kapı 3 ile bağlı); (d) TACL editörlerine onay sorusunun gönderilmesi; (e) TACL sonrası ARR/EMNLP'ye gidip gitmeme.

## Doğrulanamayanlar

- TACL'in CogSci bildirisini açıkça "arşivsel olmayan" saydığına dair yazılı hüküm; yalnız CogSci'nin kendi beyanı var.
- TACL'de uzatılmış konferans makalesi için yüzde/yenilik eşiği ve önceki sürüme atıf zorunluluğu.
- TACL'in 2027 gönderim takvimi (ilan edilmiş 1 Mart 2027 tarihi; yalnız "ayın 1'i" kuralı) ve hakem süresi.
- ARR'deki 9 ayın bitiş tarihinin tam hesabı (kısmi ay) ve geri çekilmiş makalelerin durumu.
- TACL makalesinin ACL/EMNLP'de sunumu için genel (konferansa bağlı olmayan) uygunluk kuralı.
- CogSci 2027 resmi çağrısının tüm detayları (yalnız gönderim sayfası okundu; stil dosyası, karar tarihi ayrıca kontrol edilir).

# Simple GenAI - Oddiy O'zbek Tili GenAI Modeli

Bu loyiha oddiy generativ AI modelini yaratish va o'zbek tilidagi matnlarni generatsiya qilish uchun yaratilgan.

## Loyiha Strukturasi

```
├── model.py             # Model strukturasi (LSTM-based Language Model)
├── train.py             # Modelni o'rgatish skripti
├── generate.py          # Matn generatsiya skripti
├── dataset.txt          # O'quv ma'lumotlar (o'zbek tilidagi matnlar)
├── requirements.txt     # Python kutubxonalar ro'yxati
├── setup.sh            # O'rnatish skripti
├── vocab.pkl           # Lug'at fayli (o'rgatishdan keyin yaratiladi)
├── model.pth           # O'rgatilgan model (o'rgatishdan keyin yaratiladi)
└── model_config.pkl    # Model sozlamalari (o'rgatishdan keyin yaratiladi)
```

## O'rnatish va Ishga Tushirish

### 1. Virtual Environment yaratish
```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Kutubxonlarni o'rnatish
```bash
pip install torch numpy
```

### 3. Modelni o'rgatish
```bash
python train.py
```

Bu jarayon:
- `dataset.txt` faylini o'qiydi
- Lug'at yaratadi va `vocab.pkl` da saqlaydi
- LSTM modelini o'rgatadi
- O'rgatilgan modelni `model.pth` da saqlaydi

### 4. Matn generatsiya qilish
```bash
python generate.py
```

Ikki rejim mavjud:
1. **Interaktiv rejim**: O'zingiz seed matn kiritasiz va model davomini yozadi
2. **Batch rejim**: Oldindan belgilangan seed matnlar bilan test qiladi

## Model Haqida

- **Arxitektura**: LSTM-based Language Model
- **Embedding o'lchami**: 128
- **Hidden o'lchami**: 256
- **Qatlamlar soni**: 2
- **Dropout**: 0.2-0.3

## Dataset

`dataset.txt` faylida oddiy o'zbek tilidagi iboralar va gaplar mavjud. Siz bu faylni o'z ma'lumotlaringiz bilan kengaytirishingiz mumkin.

## Interaktiv Rejim Buyruqlari

Matn generatsiya qilayotganingizda quyidagi buyruqlarni ishlatishingiz mumkin:

- `!length <son>` - Maksimal matn uzunligini o'rnatish (1-100)
- `!temp <son>` - Temperatura qiymatini o'rnatish (0.1-2.0)
- `quit` yoki `exit` - Dasturdan chiqish

### Temperatura qiymatlari:
- **0.1-0.5**: Aniq va takrorlanuvchi matnlar
- **0.8-1.0**: Muvozanatli ijodkorlik
- **1.5-2.0**: Tasodifiy va ijodiy matnlar

## Misollar

### Batch Generatsiya Natijasi:
```
1. Seed: 'salom' → 'salom ustoz'
2. Seed: 'yaxshi' → 'yaxshi fikr'
3. Seed: 'katta' → 'katta baxt'
4. Seed: 'assalom' → 'assalom bekmurod'
```

## Kengaytirish

1. **Dataset kengaytirish**: `dataset.txt` ga ko'proq matn qo'shing
2. **Model parametrlarini o'zgartirish**: `train.py` da `HIDDEN_DIM`, `NUM_LAYERS` kabi parametrlarni o'zgartiring
3. **Yangi xususiyatlar qo'shish**: `generate.py` ga yangi generatsiya rejimlarini qo'shing

## Talablar

- Python 3.7+
- PyTorch 1.9.0+
- NumPy 1.21.0+

## Muammolar va Yechimlar

1. **Model yuklanmayapti**: Avval `python train.py` ni ishga tushiring
2. **Xotira yetishmayapti**: `train.py` da `BATCH_SIZE` ni kamaytiring
3. **Model yomon natija beradi**: Dataset ni kengaytiring yoki ko'proq epoch bilan o'rgating

---

**Muallif**: Simple GenAI Loyihasi  
**Sana**: 2025  
**Litsenziya**: MIT

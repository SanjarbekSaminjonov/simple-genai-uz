#!/bin/bash

# Simple GenAI o'rnatish va ishga tushirish skripti

echo "Simple GenAI loyihasini o'rnatish boshlandi..."

# Virtual environment yaratish
echo "Virtual environment yaratilmoqda..."
python3 -m venv venv

# Virtual environment faollashtirish
echo "Virtual environment faollashtirilmoqda..."
source venv/bin/activate

# Kerakli kutubxonalarni o'rnatish
echo "Kerakli kutubxonalar o'rnatilmoqda..."
pip install --upgrade pip
pip install torch numpy

echo "O'rnatish yakunlandi!"
echo ""
echo "Loyihani ishlatish uchun:"
echo "1. Virtual environment faollashtiring: source venv/bin/activate"
echo "2. Modelni o'rgating: python train.py"
echo "3. Matn generatsiya qiling: python generate.py"
echo ""
echo "dataset.txt faylida o'quv ma'lumotlaringizni qo'shing."

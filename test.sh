#!/bin/bash

# Test skripti - interaktiv rejimni sinab ko'rish

echo "=== Simple GenAI Test ==="
echo ""

# Bir nechta test kiritmalari
echo "Test 1: 'salom' bilan boshlash"
echo "salom" | python generate.py <<EOF
1
salom
quit
EOF

echo ""
echo "Test 2: 'yaxshi' bilan boshlash"
echo "yaxshi" | python generate.py <<EOF
1
yaxshi
quit
EOF

echo ""
echo "Test 3: Bo'sh seed (random)"
echo "" | python generate.py <<EOF
1

quit
EOF

echo ""
echo "=== Testlar yakunlandi ==="

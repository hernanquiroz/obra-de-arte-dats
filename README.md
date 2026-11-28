# 🌾 COSECHA — Óleo generativo

Convierte cualquier dataset agrícola (Excel con `ID Parcela · Cultivo · Región · Superficie · Producción`)
en una pintura al óleo generativa. Cada pincelada es un dato real.

**[▶️ Ver demo en Streamlit Cloud](https://TU-USUARIO-cosecha-oleo.streamlit.app)** ← reemplaza con tu URL

## 🎨 Cómo leer la pintura

| Dato | Elemento pictórico |
|---|---|
| Región | Franja vertical del lienzo |
| Rendimiento (Ton/Ha) | Altura (escala log) |
| Superficie (Ha) | Tamaño del racimo de pinceladas |
| Producción (Ton) | Densidad de empaste |
| Cultivo | Paleta de pigmentos |

## 🚀 Ejecutar localmente

```bash
git clone https://github.com/TU-USUARIO/cosecha-oleo.git
cd cosecha-oleo
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py

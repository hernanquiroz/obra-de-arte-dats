# -*- coding: utf-8 -*-
"""
COSECHA — Generador de óleo sobre lienzo desde un dataset agrícola.
Cada pincelada es un dato: rendimiento → altura, superficie → tamaño,
producción → densidad de empaste, región → franja, cultivo → pigmento.
"""
import io
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# ============================================================
# PALETAS
# ============================================================
PALETA = {
    "Aguacate Hass" : [(107,142,35),(163,181,101),(74,102,44),(196,205,140)],
    "Arroz"         : [(212,180,131),(201,162,39),(233,214,168),(160,130,60)],
    "Cacao"         : [(92,58,33),(139,90,43),(63,40,26),(168,116,74)],
    "Caña de Azúcar": [(232,163,61),(224,138,42),(156,175,60),(246,196,110)],
    "Maíz"          : [(242,194,48),(214,160,32),(250,220,120),(180,130,40)],
    "Papa"          : [(176,142,162),(200,178,140),(139,110,124),(226,206,180)],
}
PALETA_FALLBACK = [(180,140,100),(120,140,80),(200,160,70),(90,110,70),(160,120,140)]

FONDO_REGION = {
    "Santander":(86,84,52), "Huila":(96,72,50), "Cundinamarca":(74,86,58),
    "Caldas":(92,88,60), "Tolima":(110,80,46), "Antioquia":(70,80,52),
    "Valle del Cauca":(98,76,58),
}
FONDO_FALLBACK = [(88,80,52),(96,72,50),(74,86,58),(92,88,60),(110,80,46),(70,80,52)]

# ============================================================
# DATASET DEMO
# ============================================================
DEMO = [
    ("PRC-001","Aguacate Hass","Santander",       28.50,  290.59),
    ("PRC-002","Arroz",        "Huila",            8.43,   50.51),
    ("PRC-003","Cacao",        "Cundinamarca",    14.92,   10.27),
    ("PRC-004","Aguacate Hass","Caldas",          18.07,  233.32),
    ("PRC-005","Papa",         "Tolima",          21.88,  446.53),
    ("PRC-006","Caña de Azúcar","Santander",      35.87, 3197.61),
    ("PRC-007","Cacao",        "Santander",       10.99,    8.30),
    ("PRC-008","Cacao",        "Cundinamarca",    24.35,   19.60),
    ("PRC-009","Aguacate Hass","Caldas",          27.68,  322.78),
    ("PRC-010","Maíz",         "Tolima",           4.47,   21.05),
    ("PRC-011","Papa",         "Huila",           28.32,  710.81),
    ("PRC-012","Aguacate Hass","Antioquia",        9.75,  121.38),
    ("PRC-013","Papa",         "Tolima",           5.26,  130.98),
    ("PRC-014","Papa",         "Cundinamarca",    42.83, 1053.87),
    ("PRC-015","Caña de Azúcar","Santander",      43.54, 3809.60),
    ("PRC-016","Cacao",        "Huila",           36.86,   33.22),
    ("PRC-017","Arroz",        "Tolima",          15.45,   81.26),
    ("PRC-018","Caña de Azúcar","Antioquia",       6.65,  513.70),
    ("PRC-019","Caña de Azúcar","Antioquia",      31.58, 2318.08),
    ("PRC-020","Papa",         "Valle del Cauca", 21.21,  442.17),
]
COLS = ["ID Parcela","Cultivo","Región","Superficie (Ha)","Producción (Ton)"]

# ============================================================
# UTILIDADES
# ============================================================
def mezcla(c1, c2, t):
    return tuple(int(a*(1-t)+b*t) for a, b in zip(c1, c2))

def jitter(c, rng, d=14):
    return tuple(int(np.clip(v + rng.integers(-d, d+1), 0, 255)) for v in c)

def ruido_suave(shape, escala, rng, octavas=4):
    h, w = shape
    acc, amp = np.zeros((h, w)), 1.0
    for o in range(octavas):
        sh, sw = max(2, int(h/(escala*2**o))), max(2, int(w/(escala*2**o)))
        r = (rng.random((sh, sw))*255).astype(np.uint8)
        acc += amp*np.asarray(Image.fromarray(r).resize((w, h), Image.BICUBIC), float)/255
        amp *= 0.5
    acc -= acc.min(); acc /= max(acc.max(), 1e-6)
    return acc

def pincelada(dr, rng, x, y, ang, largo, ancho, color, alpha=255):
    """Pincelada con relieve: sombra + luz + pigmento (impasto)."""
    n = max(3, int(largo/6))
    pts = []
    for i in range(n+1):
        t = i/n
        px = x + np.cos(ang)*largo*(t-0.5) + np.sin(t*np.pi)*np.cos(ang+np.pi/2)*largo*0.10*rng.normal()
        py = y + np.sin(ang)*largo*(t-0.5) + np.sin(t*np.pi)*np.sin(ang+np.pi/2)*largo*0.10*rng.normal()
        pts.append((px, py))
    capas = [(mezcla(color, (0,0,0), 0.45), (3, 4), 130),
             (mezcla(color, (255,255,255), 0.45), (-2, -3), 95),
             (color, (0, 0), alpha)]
    for col, (dx, dy), al in capas:
        c = jitter(col, rng)
        for i in range(len(pts)-1):
            w = ancho*(0.55 + 0.9*np.sin(np.pi*(i+0.5)/len(pts)))
            dr.line([(pts[i][0]+dx, pts[i][1]+dy),
                     (pts[i+1][0]+dx, pts[i+1][1]+dy)],
                    fill=c+(al,), width=max(1, int(round(w))))
        for p in (pts[0], pts[-1]):
            r = max(1, ancho/2)
            dr.ellipse([p[0]+dx-r, p[1]+dy-r, p[0]+dx+r, p[1]+dy+r],
                       fill=c+(al,))

def fondo_base(W, H, regiones, fondo_por_region, rng):
    top, hor, gnd = np.array([38,56,50.]), np.array([206,148,66.]), np.array([46,40,30.])
    hy = int(H*0.44)
    img = np.zeros((H, W, 3))
    t = np.linspace(0, 1, hy)[:, None]
    img[:hy] = top[None,None,:]*(1-t[...,None]) + hor[None,None,:]*t[...,None]
    t2 = np.linspace(0, 1, H-hy)[:, None]
    img[hy:] = hor[None,None,:]*(1-t2[...,None]) + gnd[None,None,:]*t2[...,None]

    franja = np.zeros((H, W, 3))
    n = max(len(regiones), 1)
    for i, reg in enumerate(regiones):
        x0 = int(W*(0.06 + 0.88*i/n)); x1 = int(W*(0.06 + 0.88*(i+1)/n))
        franja[hy:, x0:x1] = fondo_por_region[reg]
    franja = np.asarray(
        Image.fromarray(franja.astype(np.uint8)).filter(ImageFilter.GaussianBlur(70)),
        float)
    m = np.zeros((H, W, 1)); m[hy:] = 0.55
    img = img*(1-m) + franja*m

    img *= (0.80 + 0.45*ruido_suave((H, W), 90, rng, 5))[..., None]

    xs, ys = np.arange(W), np.arange(H)
    img *= (1 + 0.035*np.sin(xs/1.8)[None,:]*np.sin(ys/1.8)[:,None])[..., None]
    return np.clip(img, 0, 255).astype(np.uint8)

# ============================================================
# AUTO-DETECCIÓN DE COLUMNAS
# ============================================================
def auto_columns(df):
    low = {str(c).lower().strip(): c for c in df.columns}
    def find(*keys):
        for k in keys:
            for lc, orig in low.items():
                if k in lc:
                    return orig
        return None
    return {
        "id":      find("id", "parcela"),
        "cultivo": find("cultivo"),
        "region":  find("región", "region"),
        "sup":     find("superficie", "ha"),
        "prod":    find("producción", "produccion", "ton"),
    }

# ============================================================
# PINTAR EL ÓLEO
# ============================================================
def pintar_oleo(df, W=2400, H=1600, seed=11, blur=1.1):
    rng = np.random.default_rng(seed)
    cols = auto_columns(df)
    if not all(cols.values()):
        raise ValueError(f"No encontré las columnas necesarias. Detectadas: {cols}")

    df = df.dropna(subset=[cols["sup"], cols["prod"]]).copy()
    df = df[~df[cols["cultivo"]].astype(str).str.contains("=", na=False)]
    df = df[~df[cols["id"]].astype(str).str.upper().str.contains("TOTAL", na=False)]
    df[cols["sup"]]  = pd.to_numeric(df[cols["sup"]], errors="coerce")
    df[cols["prod"]] = pd.to_numeric(df[cols["prod"]], errors="coerce")
    df = df.dropna(subset=[cols["sup"], cols["prod"]])
    if df.empty:
        raise ValueError("No quedaron filas válidas tras limpiar el dataset.")

    cultivos   = df[cols["cultivo"]].astype(str).tolist()
    regiones_c = df[cols["region"]].astype(str).tolist()
    sup        = df[cols["sup"]].astype(float).tolist()
    prod       = df[cols["prod"]].astype(float).tolist()

    uniq_cultivos = list(dict.fromkeys(cultivos))
    uniq_regiones = list(dict.fromkeys(regiones_c))

    pal_por_cultivo = {
        c: PALETA.get(c, PALETA_FALLBACK[i % len(PALETA_FALLBACK)])
        for i, c in enumerate(uniq_cultivos)
    }
    fondo_por_region = {
        r: FONDO_REGION.get(r, FONDO_FALLBACK[i % len(FONDO_FALLBACK)])
        for i, r in enumerate(uniq_regiones)
    }

    base_arr = fondo_base(W, H, uniq_regiones, fondo_por_region, rng)
    img = Image.fromarray(base_arr).convert("RGBA")

    rends = [max(p/s, 1e-3) if s > 0 else 1e-3 for s, p in zip(sup, prod)]
    lr = np.log10(rends)
    lr_min, lr_max = float(np.min(lr)), float(np.max(lr))
    log_prod_min = np.log10(max(min(prod), 1e-3))
    log_prod_max = np.log10(max(max(prod), 1e-3))
    rango_log_prod = max(log_prod_max - log_prod_min, 1e-3)

    orden = sorted(range(len(df)), key=lambda k: -sup[k])
    for idx in orden:
        ri = uniq_regiones.index(regiones_c[idx])
        t_norm = (lr[idx] - lr_min) / max(lr_max - lr_min, 1e-3)
        cx = W*(0.06 + 0.88*(ri+0.5)/len(uniq_regiones)) + rng.uniform(-0.035, 0.035)*W
        cy = H*(0.80 - 0.58*t_norm) + rng.uniform(-0.03, 0.03)*H
        r  = 26 + 30*np.sqrt(max(sup[idx], 0))

        t_prod = (np.log10(max(prod[idx], 1e-3)) - log_prod_min) / rango_log_prod
        t_prod = min(max(t_prod, 0), 1)
        ns = int(np.clip(70 + 160*t_prod, 70, 230))

        pal = pal_por_cultivo[cultivos[idx]]
        capa = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        dr = ImageDraw.Draw(capa)
        for _ in range(ns):
            ang = rng.normal(0, 0.45) + (0.35 if rng.random() < 0.15 else 0)
            pincelada(
                dr, rng,
                cx + rng.normal(0, r*0.55),
                cy + rng.normal(0, r*0.45),
                ang,
                r*(0.5 + 0.9*rng.random()),
                max(3.5, r*0.05 + 8*rng.random()),
                pal[rng.integers(len(pal))],
                alpha=int(rng.uniform(175, 255)),
            )
        img = Image.alpha_composite(img, capa.filter(ImageFilter.GaussianBlur(blur)))

    # Acabados de óleo
    arr = np.asarray(img.convert("RGB"), float)

    # craquelado
    cr = Image.new("L", (W, H), 0); dc = ImageDraw.Draw(cr)
    for _ in range(260):
        x, y = rng.uniform(0, W), rng.uniform(0, H)
        ang, pts = rng.uniform(0, 2*np.pi), [(x, y)]
        for _ in range(int(rng.integers(6, 26))):
            ang += rng.normal(0, 0.5)
            x += np.cos(ang)*rng.uniform(8, 26)
            y += np.sin(ang)*rng.uniform(8, 26)
            pts.append((x, y))
        dc.line(pts, fill=int(rng.uniform(18, 45)), width=1)
    cra = np.asarray(cr.filter(ImageFilter.GaussianBlur(0.6)), float)[..., None]/255.0
    arr *= (1 - 0.55*cra)

    # viñeta
    yy, xx = np.mgrid[0:H, 0:W]
    d = np.sqrt(((xx-W/2)/(W/2))**2 + ((yy-H/2)/(H/2))**2)
    arr *= np.clip(1 - 0.35*np.clip(d-0.45, 0, None)/0.75, 0, 1)[..., None]

    # grano
    arr += rng.normal(0, 3, arr.shape)

    out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

    # Firma
    d2 = ImageDraw.Draw(out)
    try:
        f1 = ImageFont.truetype("DejaVuSerif-Bold.ttf", max(28, int(H*0.0275)))
        f2 = ImageFont.truetype("DejaVuSerif.ttf", max(16, int(H*0.016)))
    except Exception:
        f1 = f2 = ImageFont.load_default()
    d2.text((W*0.62, H*0.885), "COSECHA", font=f1, fill=(240, 226, 192))
    d2.text((W*0.62, H*0.940),
            f"{len(df)} parcelas · {len(uniq_cultivos)} cultivos · {len(uniq_regiones)} regiones",
            font=f2, fill=(224, 204, 168))

    return out

# ============================================================
# CACHÉ + CARGA DE DATOS
# ============================================================
@st.cache_data(show_spinner="🎨 Pintando óleo sobre lienzo...")
def generar_png(file_bytes: bytes, W: int, H: int, seed: int, blur: float) -> bytes:
    if not file_bytes:
        df = pd.DataFrame(DEMO, columns=COLS)
    else:
        try:
            df = pd.read_excel(io.BytesIO(file_bytes), sheet_name="Dataset_Agricultura")
        except Exception:
            df = pd.read_excel(io.BytesIO(file_bytes), sheet_name=0)
    img = pintar_oleo(df, W=W, H=H, seed=seed, blur=blur)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()

@st.cache_data
def demo_excel_bytes() -> bytes:
    df = pd.DataFrame(DEMO, columns=COLS)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        df.to_excel(w, sheet_name="Dataset_Agricultura", index=False)
    return buf.getvalue()

# ============================================================
# UI
# ============================================================
st.set_page_config(page_title="COSECHA · Óleo generativo", page_icon="🌾", layout="wide")

st.markdown("""
<style>
.block-container { padding-top: 2rem; }
h1 { letter-spacing: 0.02em; }
[data-testid="stSidebar"] { background: #efe6d2; }
</style>
""", unsafe_allow_html=True)

st.title("🌾 COSECHA — Óleo generativo")
st.caption("Cada pincelada es un dato real de tu archivo agrícola. "
           "Rendimiento → altura · Superficie → tamaño · Producción → empaste · Región → franja · Cultivo → pigmento.")

# --- Sidebar ---
with st.sidebar:
    st.header("🎨 Parámetros")

    fuente = st.radio("Fuente de datos",
                      ["Dataset de ejemplo", "Subir mi Excel"],
                      horizontal=False)
    file_bytes = b""
    if fuente == "Subir mi Excel":
        up = st.file_uploader("Archivo .xlsx", type=["xlsx", "xls"])
        if up is not None:
            file_bytes = up.getvalue()
        else:
            st.info("Sube un Excel con columnas: ID Parcela · Cultivo · Región · "
                    "Superficie (Ha) · Producción (Ton).")
    st.download_button(
        "⬇️ Descargar dataset demo (.xlsx)",
        data=demo_excel_bytes(),
        file_name="dataset_agricultura_sintetico.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    st.divider()

    res = st.select_slider(
        "Resolución",
        options=["Rápida (1600×1067)", "Recomendada (2400×1600)", "Alta (3200×2133)"],
        value="Recomendada (2400×1600)",
    )
    W, H = {
        "Rápida (1600×1067)":       (1600, 1067),
        "Recomendada (2400×1600)":  (2400, 1600),
        "Alta (3200×2133)":         (3200, 2133),
    }[res]

    seed = st.number_input("Semilla (variación)", 0, 9999, 11, step=1)
    blur = st.slider("Difuminado del empaste", 0.5, 3.0, 1.1, 0.1)

    st.divider()
    st.caption("Obra original: «COSECHA — 20 parcelas, 6 cultivos, 7 regiones» "
               "· Python + Pillow · Dominio público (CC0).")

# --- Generación ---
tab_obra, tab_datos, tab_about = st.tabs(["🖼️ Obra", "📊 Datos", "ℹ️ Cómo funciona"])

with tab_obra:
    if fuente == "Subir mi Excel" and not file_bytes:
        st.warning("Sube un archivo Excel o cambia a «Dataset de ejemplo».")
    else:
        try:
            png = generar_png(file_bytes, W, H, int(seed), float(blur))
            st.image(png, use_container_width=True)
            st.download_button(
                "⬇️ Descargar la obra (PNG)",
                data=png,
                file_name=f"cosecha_oleo_seed{seed}.png",
                mime="image/png",
                use_container_width=True,
            )
        except Exception as e:
            st.error(f"No pude pintar: {e}")

with tab_datos:
    if file_bytes:
        try:
            df = pd.read_excel(io.BytesIO(file_bytes), sheet_name="Dataset_Agricultura")
        except Exception:
            df = pd.read_excel(io.BytesIO(file_bytes), sheet_name=0)
    else:
        df = pd.DataFrame(DEMO, columns=COLS)
    st.dataframe(df, use_container_width=True, hide_index=True)

with tab_about:
    st.markdown("""
    ### Cómo se traduce el dato en pintura

    | Dato | Elemento pictórico |
    |---|---|
    | **Región** | Franja vertical del lienzo (7 bandas de color tierra) |
    | **Rendimiento (Ton/Ha)** | Altura: bajo → abajo, alto → arriba (escala log) |
    | **Superficie (Ha)** | Tamaño del racimo de pinceladas |
    | **Producción (Ton)** | Densidad de empaste (nº de pinceladas) |
    | **Cultivo** | Paleta de pigmentos |
    | **ID Parcela** | Cada racimo es una parcela distinta |

    ### Acabados
    Impasto (sombra + luz + pigmento), difuminado, craquelado, viñeta y grano
    de lienzo — todo con `Pillow` y `numpy`, sin dependencias artísticas externas.

    ### Semilla
    Cambia la semilla para obtener **variantes** de la misma obra. Perfecto para
    una serie de 3 o 5 lienzos con el mismo dataset.
    """)

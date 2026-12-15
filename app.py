import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="UAS ML - Klasifikasi Gaya Belajar & Prediksi IPK",
    layout="wide",
)

FALLBACK_PERTANYAAN = [
    f"Pertanyaan Felder-Silverman ke-{i}" for i in range(1, 33)
]

PENJELASAN_KATEGORI = {
    "Active": (
        "Cenderung memproses informasi secara aktif melalui diskusi, kerja sama"
        " kelompok, dan mencoba langsung praktik."
    ),
    "Reflective": (
        "Cenderung memproses informasi secara reflektif melalui perenungan,"
        " pengamatan, dan analisis mandiri sebelum bertindak."
    ),
    "Setara": (
        "Memiliki keseimbangan antara skor Active dan Reflective pada aturan"
        " skoring sumbu utama."
    ),
}

SKALA_LIKERT = [1, 2, 3, 4, 5]


def _ekstrak_kolom(model, fallback_cols: list[str]) -> list[str]:
  if hasattr(model, "feature_names_in_"):
    return list(model.feature_names_in_)
  if hasattr(model, "named_steps"):
    for step in reversed(list(model.named_steps.values())):
      if hasattr(step, "feature_names_in_"):
        return list(step.feature_names_in_)
    for step in model.named_steps.values():
      if hasattr(step, "transformers_"):
        for _, _, cols in step.transformers_:
          if isinstance(cols, (list, tuple, pd.Index)) and len(cols) > 0:
            return list(cols)
  return fallback_cols


@st.cache_resource(show_spinner="Memuat model machine learning...")
def muat_aset_model():
  model_cls = joblib.load("Model_klasifikasi.joblib")
  model_reg = joblib.load("Model_regresi.joblib")
  kolom_cls = _ekstrak_kolom(model_cls, FALLBACK_PERTANYAAN)
  kolom_reg = _ekstrak_kolom(model_reg, FALLBACK_PERTANYAAN)
  return model_cls, model_reg, kolom_cls, kolom_reg


def inisialisasi_state(prefix: str, cols: list[str]):
  for i in range(len(cols)):
    key = f"{prefix}_q_{i+1}"
    if key not in st.session_state:
      st.session_state[key] = 3


def terapkan_preset(prefix: str, cols: list[str], mode: str):
  nilai = [3] * len(cols)
  if mode == "active":
    for idx in range(0, min(4, len(nilai))):
      nilai[idx] = 5
    for idx in range(4, min(8, len(nilai))):
      nilai[idx] = 2
  elif mode == "reflective":
    for idx in range(0, min(4, len(nilai))):
      nilai[idx] = 2
    for idx in range(4, min(8, len(nilai))):
      nilai[idx] = 5
  elif mode == "setara":
    for idx in range(0, min(8, len(nilai))):
      nilai[idx] = 4
  for i, val in enumerate(nilai):
    st.session_state[f"{prefix}_q_{i+1}"] = val


try:
  model_klasifikasi, model_regresi, kolom_cls, kolom_reg = muat_aset_model()
except Exception as exc:
  st.error(f"Gagal memuat model tersimpan: {exc}")
  st.stop()


def render_input_pertanyaan(prefix: str, cols: list[str]):
  data = {}
  kol_kiri, kol_kanan = st.columns(2)
  for idx, nama_kol in enumerate(cols, start=1):
    target_col = kol_kiri if idx % 2 == 1 else kol_kanan
    with target_col:
      data[nama_kol] = st.select_slider(
          f"Q{idx}. {nama_kol}",
          options=SKALA_LIKERT,
          key=f"{prefix}_q_{idx}",
      )
  return data


st.title("Klasifikasi Gaya Belajar & Prediksi IPK")
st.write(
    "Framework: **Felder-Silverman** (skala Likert **1–5**). Aplikasi ini"
    " tidak meminta nama, NIM, atau identitas langsung responden."
)
st.caption(
    "Skala jawaban: 1 = Sangat Tidak Setuju | 2 = Tidak Setuju | 3 = Netral | 4"
    " = Setuju | 5 = Sangat Setuju"
)

tab_cls, tab_reg = st.tabs(["Tab Klasifikasi", "Tab Regresi"])

with tab_cls:
  st.header("Klasifikasi Gaya Belajar — Felder-Silverman")
  st.write(
      "Menentukan kategori preferensi belajar berdasarkan model klasifikasi"
      " tersimpan."
  )

  inisialisasi_state("cls", kolom_cls)
  c1, c2, c3, c4 = st.columns(4)
  with c1:
    st.button(
        "Reset (Netral 3)",
        key="btn_reset_cls",
        on_click=terapkan_preset,
        args=("cls", kolom_cls, "netral"),
    )
  with c2:
    st.button(
        "Contoh Active",
        key="btn_act_cls",
        on_click=terapkan_preset,
        args=("cls", kolom_cls, "active"),
    )
  with c3:
    st.button(
        "Contoh Reflective",
        key="btn_ref_cls",
        on_click=terapkan_preset,
        args=("cls", kolom_cls, "reflective"),
    )
  with c4:
    st.button(
        "Contoh Setara",
        key="btn_eq_cls",
        on_click=terapkan_preset,
        args=("cls", kolom_cls, "setara"),
    )

  with st.form("form_klasifikasi"):
    data_cls = render_input_pertanyaan("cls", kolom_cls)
    submit_cls = st.form_submit_button("Prediksi Gaya Belajar")

  if submit_cls:
    with st.spinner("Menghitung prediksi klasifikasi..."):
      df_input_cls = pd.DataFrame([data_cls])[kolom_cls]
      hasil_cls = model_klasifikasi.predict(df_input_cls)[0]
    st.success(f"**Kategori Prediksi:** {hasil_cls}")
    st.write("**Framework:** Felder-Silverman (sumbu Active–Reflective)")
    st.info(
        PENJELASAN_KATEGORI.get(
            hasil_cls,
            "Kategori preferensi belajar berdasarkan model klasifikasi terlatih.",
        )
    )

with tab_reg:
  st.header("Prediksi Nilai IPK — Felder-Silverman")
  st.write(
      "Memprediksi nilai IPK numerik berdasarkan jawaban model regresi"
      " tersimpan."
  )

  inisialisasi_state("reg", kolom_reg)
  r1, r2, r3, r4 = st.columns(4)
  with r1:
    st.button(
        "Reset (Netral 3)",
        key="btn_reset_reg",
        on_click=terapkan_preset,
        args=("reg", kolom_reg, "netral"),
    )
  with r2:
    st.button(
        "Contoh Active",
        key="btn_act_reg",
        on_click=terapkan_preset,
        args=("reg", kolom_reg, "active"),
    )
  with r3:
    st.button(
        "Contoh Reflective",
        key="btn_ref_reg",
        on_click=terapkan_preset,
        args=("reg", kolom_reg, "reflective"),
    )
  with r4:
    st.button(
        "Contoh Setara",
        key="btn_eq_reg",
        on_click=terapkan_preset,
        args=("reg", kolom_reg, "setara"),
    )

  with st.form("form_regresi"):
    data_reg = render_input_pertanyaan("reg", kolom_reg)
    submit_reg = st.form_submit_button("Prediksi IPK")

  if submit_reg:
    with st.spinner("Menghitung prediksi IPK..."):
      df_input_reg = pd.DataFrame([data_reg])[kolom_reg]
      pred_ipk = float(model_regresi.predict(df_input_reg)[0])
    st.success(f"**Prediksi IPK:** {pred_ipk:.2f}")
    if pred_ipk < 0.0 or pred_ipk > 4.0:
      st.warning(
          f"Peringatan: Nilai prediksi IPK ({pred_ipk:.2f}) berada di luar"
          " rentang standar (0.00 – 4.00)."
      )
    st.warning(
        "Disclaimer: Prediksi ini merupakan keluaran model machine learning"
        " dari data survei dan bukan merupakan nilai IPK resmi maupun jaminan"
        " capaian akademik mahasiswa."
    )

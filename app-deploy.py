# app.py
import streamlit as st
from PIL import Image
import numpy as np
import onnxruntime as ort
import json
import pandas as pd
import altair as alt
from datetime import datetime

# ----------------------------------------
# PAGE CONFIG
# ----------------------------------------
st.set_page_config(page_title="PadiSehat", layout="wide", page_icon="🌾")

# Sidebar Navigation
st.sidebar.title("🌾 PadiSehat")
menu = st.sidebar.radio("Fitur:", ["Deteksi Penyakit", "Dashboard Monitoring", "Logbook Digital", "Informasi Terkini"])

# Load metadata ONNX model
with open("model_metadata.json") as f:
    meta = json.load(f)

# ----------------------------------------
# 1️⃣ DETEKSI PENYAKIT
# ----------------------------------------
if menu == "Deteksi Penyakit":
    st.title("🩺 Deteksi Penyakit Otomatis")
    st.write("Unggah foto daun padi untuk diagnosis instan menggunakan AI.")
    
    uploaded_file = st.file_uploader("Pilih foto daun", type=["jpg","png"])
    if uploaded_file:
        img = Image.open(uploaded_file).resize((224,224))
        st.image(img, caption="Foto Daun", use_column_width=True)

        x = np.array(img)/255.0
        x = x[np.newaxis,...].astype(np.float32)

        session = ort.InferenceSession("model.onnx")
        input_name = session.get_inputs()[0].name

        with st.spinner("Sedang memprediksi..."):
            pred = session.run(None, {input_name: x})[0]
            pred_idx = np.argmax(pred)
            label = meta["class_names"][str(pred_idx)]
            label_ind = meta["label_map"][label]

        st.success(f"Prediksi: {label_ind} (Confidence: {pred[0][pred_idx]:.2f})")

# ----------------------------------------
# 2️⃣ DASHBOARD MONITORING
# ----------------------------------------
elif menu == "Dashboard Monitoring":
    st.title("📊 Dashboard Monitoring Real-time")
    st.write("Pantau penyebaran penyakit padi di tiap wilayah/kecamatan.")
    
    # Contoh dataset dummy
    data = pd.DataFrame({
        "Kecamatan":["A","B","C","D"],
        "Bacterial Leaf Blight":[5,3,1,0],
        "Brown Spot":[2,1,0,1],
        "Leaf Blast":[1,2,0,1]
    })

    kecamatan = st.selectbox("Pilih Kecamatan", data["Kecamatan"].unique())
    filtered = data[data["Kecamatan"]==kecamatan]

    chart = alt.Chart(filtered.melt(id_vars=["Kecamatan"], var_name="Penyakit", value_name="Jumlah")).mark_bar().encode(
        x="Penyakit",
        y="Jumlah",
        color="Penyakit"
    ).properties(height=400)
    
    st.altair_chart(chart, use_container_width=True)

# ----------------------------------------
# 3️⃣ LOGBOOK DIGITAL
# ----------------------------------------
elif menu == "Logbook Digital":
    st.title("📖 Logbook Digital")
    st.write("Catat riwayat perawatan dan status penyakit tanaman.")

    with st.form("logbook_form"):
        tanggal = st.date_input("Tanggal", value=datetime.today())
        kecamatan = st.text_input("Kecamatan")
        penyakit = st.selectbox("Penyakit", list(meta["label_map"].values()))
        tindakan = st.text_area("Tindakan / Perawatan")
        foto = st.file_uploader("Foto Tambahan", type=["jpg","png"])
        submitted = st.form_submit_button("Simpan Log")
        
        if submitted:
            st.success("Log berhasil disimpan!")
            st.write(f"{tanggal} | {kecamatan} | {penyakit} | {tindakan}")
            if foto:
                st.image(Image.open(foto), caption="Foto Log", use_column_width=True)

# ----------------------------------------
# 4️⃣ INFORMASI TERKINI
# ----------------------------------------
elif menu == "Informasi Terkini":
    st.title("📰 Informasi Terkini")
    st.write("Berita dan tips pencegahan penyakit padi.")
    
    news = [
        {"judul":"Hawar Daun Meluas di Jawa Tengah", "isi":"Pastikan irigasi terkontrol dan lakukan penyemprotan fungisida."},
        {"judul":"Tips Pencegahan Blast Daun", "isi":"Gunakan varietas tahan dan rotasi tanaman."},
        {"judul":"Brown Spot Tumbuh Pesat", "isi":"Cek kelembaban tanah dan jangan terlalu padat menanam bibit."}
    ]
    
    for item in news:
        st.subheader(item["judul"])
        st.write(item["isi"])
        st.markdown("---")

import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
	page_title="belajar klasifkasi apel",
	page_icon="🍎"
)
model=joblib.load("model.joblib")
st.title("🍎 belajar klasifikasi apel")
st.markdown("aplikasi machine learning apel")
diameter=st.slider("Diameter",5.00,7.50,6.5)
berat=st.slider("Berat",100.0,300.0,110.0)
tebal_kulit=st.slider("Tebal Kulit",0.8,0.94,0.55)
kadar_gula=st.slider("Kadar gula",8.0,15.0,6.5)
asal_daerah=st.pills("Asal daerah",["Garut","Malang","Boyolali"],default="Boyolali")
warna=st.pills("warna",["kuning kemerahan","merah","hijau"],default="merah")
musim_panen=st.pills("Musim Panen",["kemarau","hujan"],default="hujan")
if st.button("prediksi",type="primary"):
	data_baru=pd.DataFrame([[diameter,berat,tebal_kulit,kadar_gula,asal_daerah,warna,musim_panen]],columns=["diameter","berat","tebal_kulit","kadar_gula","asal_daerah","warna","musim_panen"])
	prediksi=model.predict(data_baru)[0]
	presentase=max(model.predict_proba(data_baru)[0])
	st.success(f"model memprediksi **{prediksi}** dengan tingkat keyakinan **{presentase*100:.2f}%**")
	st.balloons()
st.divider()


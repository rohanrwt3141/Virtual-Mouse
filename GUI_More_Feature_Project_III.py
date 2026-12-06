import streamlit as st
from More_Feature_Hand_Project_III import handDetection

st.title("Virtual Mouse")
st.write(
    "☝️ Move | ✌️ Left click | 🤟 Right click | 🤏 Pinch = Drag & Drop | 🤘 Double click | 🖐️ Four fingers = Scroll | ✊ Pause")

on = st.toggle("Activate Virtual Mouse")

if on:
    box = st.empty()
    try:
        handDetection(box)
    except Exception as e:
        st.error(f"Error: {e}")
else:
    st.info("Virtual mouse is OFF")

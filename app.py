import streamlit as st
import numpy as np
import pandas as pd
import json
from tensorflow.keras.models import load_model
import joblib

# ------------------------------
# LOAD MODELS + LISTS
# ------------------------------
nn_model = load_model("nn_injury_model.keras")
scaler = joblib.load("scaler.pkl")
imputer = joblib.load("imputer.pkl")

# Load lists
with open("league_list.json") as f:
    league_list = json.load(f)

with open("position_list.json") as f:
    position_list = json.load(f)

with open("foot_list.json") as f:
    foot_list = json.load(f)


# ------------------------------
# PAGE HEADER
# ------------------------------
st.title("⚽ Football Injury Day Predictor")


# ------------------------------
# USER INPUT FIELDS
# ------------------------------
minutes = st.number_input("Minutes Played This Season", 0, 10000, 0)
games = st.number_input("Games Played This Season", 0, 60, 0)

yellow = st.number_input("Yellow Cards", 0, 30, 0)
red = st.number_input("Direct Red Cards", 0, 10, 0)

age = st.number_input("Age", 14, 50, 20)
height = st.number_input("Height (cm)", 120, 220, 180)

league_choice = st.selectbox("League / Competition", league_list)
position_choice = st.selectbox("Position", position_list)
foot_choice = st.selectbox("Preferred Foot", foot_list)

prev_days_missed = st.number_input("Previous Days Missed Due to Injuries", 0, 500, 0)
prev_minutes = st.number_input("Previous Minutes Played", 0, 10000, 0)
prev_games = st.number_input("Previous Games Played", 0, 200, 0)

# ------------------------------
# ENCODING (MATCH YOUR TRAINING)
# ------------------------------
# 1) Preferred Foot
foot_left = 1 if foot_choice == "left" else 0
foot_right = 1 if foot_choice == "right" else 0
foot_both = 1 if foot_choice == "both" else 0

# 2) League → encode by index in list
league_code = league_list.index(league_choice)

# 3) Position one-hot (dynamic)
position_encoded = {f"pos_{p}": 0 for p in position_list}
position_encoded[f"pos_{position_choice}"] = 1


# ------------------------------
# BUILD INPUT ROW
# ------------------------------
input_dict = {
    "minutes_played": minutes,
    "games_played": games,
    "yellow_cards": yellow,
    "direct_red_cards": red,
    "age": age,
    "height": height,
    "league_code": league_code,
    "prev_days_missed": prev_days_missed,
    "prev_minutes_played": prev_minutes,
    "prev_games_played": prev_games,
    "foot_left": foot_left,
    "foot_right": foot_right,
    "foot_both": foot_both,
}

input_dict.update(position_encoded)

input_df = pd.DataFrame([input_dict])

# ------------------------------
# APPLY IMPUTER + SCALER
# ------------------------------
input_imputed = imputer.transform(input_df)
input_scaled = scaler.transform(input_imputed)

# ------------------------------
# PREDICT
# ------------------------------
if st.button("Predict Injury Days"):
    prediction = nn_model.predict(input_scaled)[0][0]

    st.subheader("📌 Predicted Days Missed:")
    st.success(f"**{prediction:.2f} days**")

import streamlit as st
import pandas as pd
import plotly.express as px
import laya

st.set_page_config(page_title="MEDGUARD AI", page_icon="🏥", layout="wide")

st.title("🏥 MEDGUARD AI")
st.subheader("Système intelligent d'aide à la classification des urgences")
st.info(
    "Prototype éducatif utilisant un modèle de recherche (Laya Medical Escalation). "
    "Ne pas utiliser pour le triage de vrais patients."
)

CRITERIA = {
    "esi-1": "ESI 1 Resuscitation: requires immediate life-saving intervention "
             "(e.g. cardiac arrest, intubation, severe respiratory distress).",
    "esi-2": "ESI 2 Emergent: high-risk, drowsy/confused, severe pain; should not wait.",
    "esi-3": "ESI 3 Urgent: needs two or more resources (labs, imaging, IV fluids); vitals stable.",
    "esi-4": "ESI 4 Less urgent: needs one resource (x-ray, prescription, simple procedure).",
    "esi-5": "ESI 5 Non-urgent: needs no resources; can be referred or discharged.",
}

@st.cache_resource
def load_model():
    return laya.load("impacte/laya-medical-escalation")

router = load_model()

if "queue" not in st.session_state:
    st.session_state.queue = []

def predict(record):
    res = router.predict(record, {"route": {
        "type": "choice",
        "instructions": "You are an emergency department triage nurse. Based only on the "
                        "triage record, assign the correct Emergency Severity Index (ESI) level.",
        "criteria": CRITERIA,
    }})
    out = res["answers"]["route"]
    return int(out["choice"].replace("esi-", "")), out["probabilities"]

def category(esi):
    return "HIGH" if esi <= 2 else ("MEDIUM" if esi == 3 else "LOW")

# ---------- Formulaire ----------
st.header("Nouveau patient (fictif)")
name = st.text_input("Identifiant du patient", f"Patient {len(st.session_state.queue) + 1}")
col1, col2, col3 = st.columns(3)
with col1:
    age = st.number_input("Âge", 0, 110, 58)
    sex = st.selectbox("Sexe", ["male", "female"])
    complaint = st.text_input("Motif de consultation (en anglais)", "chest pain, shortness of breath")
with col2:
    hr = st.number_input("Fréquence cardiaque (bpm)", 20, 250, 118)
    sys_bp = st.number_input("Tension systolique", 40, 260, 88)
    dia_bp = st.number_input("Tension diastolique", 20, 160, 54)
with col3:
    rr = st.number_input("Fréquence respiratoire (/min)", 4, 60, 28)
    spo2 = st.number_input("SpO2 (%)", 50, 100, 89)
    temp_c = st.number_input("Température (°C)", 30.0, 43.0, 36.9, step=0.1)
col4, col5 = st.columns(2)
with col4:
    arrival = st.selectbox("Mode d'arrivée", ["ambulance", "walk-in", "other"])
with col5:
    prior = st.number_input("Visites précédentes aux urgences", 0, 50, 3)

if st.button("➕ Ajouter à la file d'attente"):
    temp_f = round(temp_c * 9 / 5 + 32, 1)
    record = (
        f"Emergency department triage record. Patient: {age}-year-old {sex}. "
        f"Chief complaint: {complaint}. "
        f"Triage vitals: HR {hr}, BP {sys_bp}/{dia_bp}, RR {rr}, SpO2 {spo2}% on room air, "
        f"temperature {temp_f} F. Arrival: {arrival}. History: {prior} prior ED visits."
    )
    with st.spinner("Analyse en cours..."):
        esi, probs = predict(record)
    st.session_state.queue.append({
        "Patient": name,
        "ESI": esi,
        "Risque élevé (%)": round((probs["esi-1"] + probs["esi-2"]) * 100, 1),
        "Motif": complaint,
        "FC": hr,
        "SpO2": spo2,
        "probs": probs,
    })
    st.rerun()

# ---------- File d'attente classée ----------
st.header("File d'attente classée par priorité")

if not st.session_state.queue:
    st.write("Aucun patient pour le moment. Ajoute un patient avec le formulaire ci-dessus.")
else:
    df = pd.DataFrame(st.session_state.queue)
    df = df.sort_values(by=["ESI", "Risque élevé (%)"], ascending=[True, False]).reset_index(drop=True)
    df.insert(0, "Priorité", df.index + 1)
    df["Catégorie"] = df["ESI"].map(category)

    first = df.iloc[0]
    st.error(
        f"➡️ Prochain patient à prendre en charge : {first['Patient']} "
        f"(ESI {first['ESI']}, risque élevé {first['Risque élevé (%)']} %)"
    )

    st.dataframe(
        df[["Priorité", "Patient", "ESI", "Catégorie", "Risque élevé (%)", "Motif", "FC", "SpO2"]],
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Détail des scores d'un patient")
    chosen = st.selectbox("Choisir un patient", df["Patient"].tolist())
    entry = next(p for p in st.session_state.queue if p["Patient"] == chosen)
    gdf = pd.DataFrame({
        "Niveau ESI": [f"ESI {k[-1]}" for k in entry["probs"]],
        "Score (%)": [round(v * 100, 2) for v in entry["probs"].values()],
    })
    fig = px.bar(gdf, x="Niveau ESI", y="Score (%)", text="Score (%)",
                 title=f"Scores retournés par le modèle : {chosen}")
    st.plotly_chart(fig, use_container_width=True)

    if st.button("🗑️ Vider la file d'attente"):
        st.session_state.queue = []
        st.rerun()

st.caption(
    "Les scores sont des sorties du modèle et ne représentent "
    "pas des probabilités cliniques validées. Le classement (ESI puis score de risque) "
    "est une règle simple de démonstration, non validée cliniquement."
)

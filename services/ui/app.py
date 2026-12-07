"""Interfaz web (Streamlit) que consume la API desplegada en Kubernetes.

Dentro del clúster llama al Service `hotel-api` por su DNS interno; cada petición abre una
conexión nueva (requests sin Session), así kube-proxy la reparte entre las réplicas y la
pestaña "Balanceo" muestra qué pod atendió cada una.
"""

import os
import time
from collections import Counter

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:30080")
MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]  # fmt: skip

st.set_page_config(page_title="Cancelación de reservas", page_icon="🏨", layout="wide")


def api_get(path: str) -> dict:
    r = requests.get(f"{API_URL}{path}", timeout=5)
    r.raise_for_status()
    return r.json()


def api_predict(bookings: list[dict]) -> dict:
    r = requests.post(f"{API_URL}/predict", json={"bookings": bookings}, timeout=30)
    if r.status_code == 422:
        st.error(f"Datos inválidos: {r.json()['detail']}")
        st.stop()
    r.raise_for_status()
    return r.json()


def short(pod: str) -> str:
    """hotel-api-7989cf575-rhdh2 -> rhdh2 (sufijo único de cada réplica)."""
    return pod.rsplit("-", 1)[-1]


# ---------------------------------------------------------------- barra lateral
with st.sidebar:
    st.header("Servicio")
    st.caption(f"API: `{API_URL}`")
    try:
        info = api_get("/info")
        st.success("API disponible")
        st.write(f"**Modelo:** {info['model_name']}")
        st.write(f"**Alias:** `{info['model_alias']}` → versión **{info['model_version']}**")
        st.write(f"**Run MLflow:** `{info['run_id']}`")
        st.write(f"**Pod que respondió:** `{info['pod']}`")
    except requests.RequestException as exc:
        st.error(f"No se pudo contactar la API: {exc}")

st.title("🏨 ¿Se cancelará esta reserva?")
tab_pred, tab_lote, tab_lb = st.tabs(["Predicción", "Lote CSV", "Balanceo entre réplicas"])

# ---------------------------------------------------------------- predicción individual
with tab_pred:
    with st.form("reserva"):
        c1, c2, c3 = st.columns(3)
        with c1:
            hotel = st.selectbox("Hotel", ["City Hotel", "Resort Hotel"])
            month = st.selectbox("Mes de llegada", MONTHS, index=7)
            lead_time = st.number_input("Días de anticipación", 0, 800, 120)
            week = st.number_input("Noches entre semana", 0, 60, 3)
            weekend = st.number_input("Noches de fin de semana", 0, 30, 1)
            adr = st.number_input("Tarifa media diaria (EUR)", 0.0, 1000.0, 110.0)
        with c2:
            market = st.selectbox(
                "Segmento",
                ["Online TA", "Offline TA/TO", "Groups", "Direct", "Corporate", "Complementary", "Aviation"],
            )
            channel = st.selectbox("Canal", ["TA/TO", "Direct", "Corporate", "GDS"])
            deposit = st.selectbox("Depósito", ["No Deposit", "Non Refund", "Refundable"])
            customer = st.selectbox("Tipo de cliente", ["Transient", "Transient-Party", "Contract", "Group"])
            meal = st.selectbox("Régimen", ["BB", "HB", "FB", "SC"])
            room = st.selectbox("Habitación reservada", list("ABCDEFGHLP"))
        with c3:
            adults = st.number_input("Adultos", 0, 60, 2)
            children = st.number_input("Niños", 0, 10, 0)
            babies = st.number_input("Bebés", 0, 10, 0)
            requests_n = st.number_input("Pedidos especiales", 0, 5, 0)
            parking = st.number_input("Plazas de parking", 0, 8, 0)
            repeated = st.checkbox("Cliente repetido")
            prev_cancel = st.number_input("Cancelaciones previas", 0, 50, 0)
            prev_ok = st.number_input("Reservas previas no canceladas", 0, 100, 0)
            waiting = st.number_input("Días en lista de espera", 0, 400, 0)
        submitted = st.form_submit_button("Predecir", type="primary")

    if submitted:
        booking = {
            "hotel": hotel, "arrival_date_month": month, "meal": meal, "market_segment": market,
            "distribution_channel": channel, "reserved_room_type": room, "deposit_type": deposit,
            "customer_type": customer, "lead_time": lead_time, "stays_in_weekend_nights": weekend,
            "stays_in_week_nights": week, "adults": adults, "children": children, "babies": babies,
            "is_repeated_guest": int(repeated), "previous_cancellations": prev_cancel,
            "previous_bookings_not_canceled": prev_ok, "days_in_waiting_list": waiting, "adr": adr,
            "required_car_parking_spaces": parking, "total_of_special_requests": requests_n,
        }  # fmt: skip
        res = api_predict([booking])
        p = res["predictions"][0]
        m1, m2, m3 = st.columns(3)
        m1.metric("Probabilidad de cancelación", f"{p['cancel_probability']:.1%}")
        m2.metric("Decisión (umbral 0.5)", "Cancelará" if p["will_cancel"] else "Se mantendrá")
        m3.metric("Atendido por (pod)", short(res["pod"]))
        st.progress(p["cancel_probability"])
        st.caption(
            f"Pod `{res['pod']}` · modelo {res['model_name']} v{res['model_version']} · run `{res['run_id']}`"
        )

# ---------------------------------------------------------------- lote CSV
with tab_lote:
    st.write("Suba un CSV con las 21 columnas del modelo (por ejemplo `examples/lote_ejemplo.csv`).")
    file = st.file_uploader("CSV de reservas", type="csv")
    if file:
        df = pd.read_csv(file)
        res = api_predict(df.head(1000).to_dict(orient="records"))
        df = df.head(1000).assign(
            prob_cancelacion=[p["cancel_probability"] for p in res["predictions"]],
            cancelara=[p["will_cancel"] for p in res["predictions"]],
        )
        st.write(f"{len(df)} reservas · tasa de cancelación esperada: **{df.prob_cancelacion.mean():.1%}**")
        st.dataframe(df.sort_values("prob_cancelacion", ascending=False), use_container_width=True)
        st.download_button("Descargar resultados", df.to_csv(index=False), "predicciones.csv")

# ---------------------------------------------------------------- balanceo
with tab_lb:
    st.write(
        "Envía N peticiones a la API, cada una por una **conexión nueva**. "
        "El Service de Kubernetes reparte conexiones entre las réplicas listas."
    )
    n = st.slider("Número de peticiones", 10, 200, 50, step=10)
    if st.button("Enviar peticiones"):
        pods, errors, t0 = [], 0, time.perf_counter()
        bar = st.progress(0.0)
        for i in range(n):
            try:
                pods.append(api_get("/info")["pod"])
            except requests.RequestException:
                errors += 1
            bar.progress((i + 1) / n)
        elapsed = time.perf_counter() - t0
        counts = pd.DataFrame(Counter(pods).most_common(), columns=["pod", "peticiones"]).set_index("pod")
        st.bar_chart(counts.rename(index=short), horizontal=True)
        st.dataframe(counts, use_container_width=True)
        st.caption(f"{len(counts)} pods distintos · {errors} errores · {elapsed:.1f} s")

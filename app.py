import streamlit as st
import pandas as pd
import numpy as np
import requests
import folium
from streamlit_folium import st_folium
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from math import radians, sin, cos, sqrt, atan2
from datetime import datetime
from urllib.parse import quote

st.set_page_config(page_title="LOGIHOME OPTIMIZER", page_icon="🚚", layout="wide")

# ---------------- CONFIGURATION ----------------
WAREHOUSE = {"name": "Entrepôt LOGIHOME – Garonor", "lat": 48.953, "lon": 2.463}
PRODUCTS = ["Lave-linge", "Réfrigérateur", "Lave-vaisselle", "Téléviseur", "Four"]
PRODUCT_BASE = {"Lave-linge": 38, "Réfrigérateur": 48, "Lave-vaisselle": 32, "Téléviseur": 18, "Four": 27}
OSRM_BASE = "https://router.project-osrm.org"
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
HEADERS = {"User-Agent": "LOGIHOME-Optimizer-Academic-Demo/2.0 (student project)"}

st.markdown("""
<style>
.block-container {padding-top: 1.4rem; padding-bottom: 2rem;}
[data-testid="stMetric"] {background: rgba(120,120,120,.07); padding: 14px; border-radius: 12px;}
.small-note {font-size: .86rem; opacity: .8;}
</style>
""", unsafe_allow_html=True)

# ---------------- DATA / MODEL ----------------
@st.cache_data
def make_history(n=500, seed=7):
    rng = np.random.default_rng(seed)
    products = rng.choice(PRODUCTS, n)
    floors = rng.integers(0, 8, n)
    elevator = rng.choice([0, 1], n, p=[.35, .65])
    install = rng.choice([0, 1], n, p=[.55, .45])
    bulky = np.isin(products, ["Lave-linge", "Réfrigérateur"])
    duration = np.array([PRODUCT_BASE[p] for p in products], dtype=float)
    duration += floors * np.where(elevator == 1, 1.4, 4.2)
    duration += install * 17 + bulky * 5 + rng.normal(0, 5, n)
    duration = np.clip(duration, 8, None)
    return pd.DataFrame({
        "produit": products, "etage": floors, "ascenseur": elevator,
        "installation": install, "duree_reelle_min": np.round(duration, 1)
    })

@st.cache_resource
def train_model():
    hist = make_history()
    X = pd.get_dummies(hist[["produit", "etage", "ascenseur", "installation"]], columns=["produit"])
    model = RandomForestRegressor(n_estimators=160, random_state=11, min_samples_leaf=2)
    model.fit(X, hist["duree_reelle_min"])
    return model, list(X.columns), hist

def predict_duration(model, columns, orders):
    features = orders[["produit", "etage", "ascenseur", "installation"]].copy()
    X = pd.get_dummies(features, columns=["produit"]).reindex(columns=columns, fill_value=0)
    return model.predict(X)

def haversine(a, b):
    r = 6371
    lat1, lon1 = radians(a[0]), radians(a[1])
    lat2, lon2 = radians(b[0]), radians(b[1])
    dlat, dlon = lat2-lat1, lon2-lon1
    h = sin(dlat/2)**2 + cos(lat1)*cos(lat2)*sin(dlon/2)**2
    return 2*r*atan2(sqrt(h), sqrt(1-h))

TOWNS = [
    ("Aulnay-sous-Bois", 48.938, 2.490), ("Le Blanc-Mesnil", 48.938, 2.461),
    ("Drancy", 48.925, 2.445), ("Bondy", 48.902, 2.482),
    ("Sevran", 48.933, 2.529), ("Livry-Gargan", 48.919, 2.536),
    ("Villepinte", 48.962, 2.542), ("Tremblay-en-France", 48.987, 2.568),
    ("Gonesse", 48.986, 2.448), ("Gagny", 48.883, 2.537),
    ("Noisy-le-Sec", 48.891, 2.459), ("Rosny-sous-Bois", 48.870, 2.486),
    ("Pantin", 48.895, 2.402), ("Bobigny", 48.910, 2.439),
    ("Montfermeil", 48.898, 2.563), ("Clichy-sous-Bois", 48.910, 2.553),
    ("Paris 19e", 48.882, 2.382), ("Saint-Denis", 48.936, 2.357),
    ("Aubervilliers", 48.914, 2.383), ("Pierrefitte-sur-Seine", 48.964, 2.361),
    ("Mitry-Mory", 48.983, 2.613), ("Villemomble", 48.883, 2.506),
    ("Neuilly-sur-Marne", 48.854, 2.545), ("Le Bourget", 48.934, 2.427)
]

def make_orders(n=15, seed=23):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        town, lat, lon = TOWNS[i % len(TOWNS)]
        rows.append({
            "commande": f"LH-{1001+i}", "ville": town,
            "adresse": town, "lat": lat + rng.normal(0, .002), "lon": lon + rng.normal(0, .002),
            "produit": rng.choice(PRODUCTS), "etage": int(rng.integers(0, 7)),
            "ascenseur": int(rng.choice([0, 1], p=[.35, .65])),
            "installation": int(rng.choice([0, 1], p=[.55, .45])),
            "debut_creneau": int(rng.choice([9, 10, 11, 13, 14, 15])),
            "fin_creneau": int(rng.choice([11, 12, 13, 15, 16, 17, 18]))
        })
    df = pd.DataFrame(rows)
    df["fin_creneau"] = np.maximum(df["fin_creneau"], df["debut_creneau"] + 2)
    return df

# ---------------- REAL ROAD ROUTING ----------------
@st.cache_data(ttl=1800, show_spinner=False)
def geocode_address(address):
    params = {"q": address, "format": "jsonv2", "limit": 1, "countrycodes": "fr"}
    response = requests.get(NOMINATIM_URL, params=params, headers=HEADERS, timeout=20)
    response.raise_for_status()
    results = response.json()
    if not results:
        return None
    item = results[0]
    return {"lat": float(item["lat"]), "lon": float(item["lon"]), "label": item.get("display_name", address)}

@st.cache_data(ttl=900, show_spinner=False)
def osrm_route(coords):
    # coords: tuple of (lon, lat) in route order
    coord_text = ";".join(f"{lon:.6f},{lat:.6f}" for lon, lat in coords)
    url = f"{OSRM_BASE}/route/v1/driving/{coord_text}"
    response = requests.get(url, params={"overview": "full", "geometries": "geojson", "steps": "false"}, timeout=30)
    response.raise_for_status()
    data = response.json()
    if data.get("code") != "Ok" or not data.get("routes"):
        raise RuntimeError(data.get("message", "Aucun itinéraire routier trouvé"))
    route = data["routes"][0]
    # GeoJSON coordinates are [lon, lat], Folium wants [lat, lon]
    geometry = [[lat, lon] for lon, lat in route["geometry"]["coordinates"]]
    return {"distance_km": route["distance"] / 1000, "duration_min": route["duration"] / 60, "geometry": geometry}

@st.cache_data(ttl=900, show_spinner=False)
def osrm_table(coords):
    coord_text = ";".join(f"{lon:.6f},{lat:.6f}" for lon, lat in coords)
    url = f"{OSRM_BASE}/table/v1/driving/{coord_text}"
    response = requests.get(url, params={"annotations": "distance,duration"}, timeout=30)
    response.raise_for_status()
    data = response.json()
    if data.get("code") != "Ok":
        raise RuntimeError(data.get("message", "Matrice routière indisponible"))
    return np.array(data["distances"], dtype=float), np.array(data["durations"], dtype=float)

def nearest_neighbor_order(stops, start=(WAREHOUSE["lat"], WAREHOUSE["lon"])):
    if len(stops) <= 1:
        return stops
    # OSRM table matrix; use road distances, not straight-line distance.
    all_points = [(start[1], start[0])] + [(float(s["lon"]), float(s["lat"])) for s in stops]
    distances, _ = osrm_table(tuple(all_points))
    remaining = list(range(1, len(all_points)))
    order, current = [], 0
    while remaining:
        nxt = min(remaining, key=lambda idx: distances[current, idx] if np.isfinite(distances[current, idx]) else 1e15)
        order.append(stops[nxt-1])
        remaining.remove(nxt)
        current = nxt
    return order

def assign_groups(orders, n_vehicles, capacity, optimized):
    work = orders.copy()
    work["duree"] = np.asarray(work["duree"])
    if optimized:
        work = work.sort_values(["debut_creneau", "ville", "commande"])
    else:
        work = work.sort_values("commande")
    groups = [[] for _ in range(n_vehicles)]
    loads = [0] * n_vehicles
    for _, row in work.iterrows():
        eligible = [i for i in range(n_vehicles) if loads[i] < capacity]
        if not eligible:
            break
        if optimized:
            v = min(eligible, key=lambda i: (loads[i], i))
        else:
            v = min(eligible, key=lambda i: loads[i])
        groups[v].append(row.to_dict())
        loads[v] += 1
    return groups

def build_road_routes(orders, durations, n_vehicles, capacity, optimized=True):
    work = orders.copy().reset_index(drop=True)
    work["duree"] = np.asarray(durations)
    groups = assign_groups(work, n_vehicles, capacity, optimized)
    results = []
    for vehicle_idx, stops in enumerate(groups, 1):
        if not stops:
            continue
        if optimized:
            stops = nearest_neighbor_order(stops)
        coords = [(WAREHOUSE["lon"], WAREHOUSE["lat"])] + [(s["lon"], s["lat"]) for s in stops] + [(WAREHOUSE["lon"], WAREHOUSE["lat"])]
        road = osrm_route(tuple((float(lon), float(lat)) for lon, lat in coords))
        # Estimate schedule from road legs using pairwise OSRM durations
        _, durations_matrix = osrm_table(tuple((float(lon), float(lat)) for lon, lat in coords))
        elapsed = 8 * 60
        details = []
        late = 0
        for idx, stop in enumerate(stops, start=1):
            drive = durations_matrix[idx-1, idx] / 60 if np.isfinite(durations_matrix[idx-1, idx]) else 0
            arrival = elapsed + drive
            window_start = float(stop["debut_creneau"]) * 60
            window_end = float(stop["fin_creneau"]) * 60
            service_start = max(arrival, window_start)
            if service_start > window_end:
                late += 1
            departure = service_start + float(stop["duree"])
            details.append({**stop, "vehicule": f"Fourgon {vehicle_idx}", "arrivee": arrival,
                            "debut_service": service_start, "depart": departure})
            elapsed = departure
        results.append({"vehicule": f"Fourgon {vehicle_idx}", "km": road["distance_km"],
                        "drive_min": road["duration_min"], "fin_min": elapsed,
                        "retards": late, "details": details, "geometry": road["geometry"]})
    return results

def route_metrics(routes):
    return {"km": sum(r["km"] for r in routes), "retards": sum(r["retards"] for r in routes),
            "vehicules": len(routes),
            "duree": max([r["fin_min"] for r in routes], default=8*60) - 8*60,
            "conduite": sum(r["drive_min"] for r in routes)}

def make_map(routes=None, single_geometry=None, markers=None):
    fmap = folium.Map(location=[WAREHOUSE["lat"], WAREHOUSE["lon"]], zoom_start=10, control_scale=True)
    folium.Marker([WAREHOUSE["lat"], WAREHOUSE["lon"]], tooltip=WAREHOUSE["name"],
                  icon=folium.Icon(color="black", icon="home")).add_to(fmap)
    palette = ["blue", "green", "purple", "orange", "red"]
    if routes:
        for i, route in enumerate(routes):
            color = palette[i % len(palette)]
            folium.PolyLine(route["geometry"], color=color, weight=5, opacity=.85,
                            tooltip=f'{route["vehicule"]} – {route["km"]:.1f} km').add_to(fmap)
            for j, stop in enumerate(route["details"], 1):
                folium.Marker([stop["lat"], stop["lon"]],
                    tooltip=f'{route["vehicule"]} · {stop["commande"]} · {stop["ville"]}',
                    popup=f'{stop["commande"]} | {stop["produit"]} | durée prédite : {stop["duree"]:.0f} min',
                    icon=folium.DivIcon(html=f'<div style="font-size:12px;font-weight:bold;color:white;background:{color};border-radius:50%;width:25px;height:25px;text-align:center;line-height:25px">{j}</div>')).add_to(fmap)
    if single_geometry:
        folium.PolyLine(single_geometry, color="blue", weight=6, opacity=.9, tooltip="Itinéraire routier").add_to(fmap)
    if markers:
        for label, lat, lon, color in markers:
            folium.Marker([lat, lon], tooltip=label, icon=folium.Icon(color=color)).add_to(fmap)
    return fmap

# ---------------- APP STATE ----------------
model, model_columns, history = train_model()
if "orders" not in st.session_state:
    st.session_state.orders = make_orders(15)
if "next_order" not in st.session_state:
    st.session_state.next_order = 1016

st.title("🚚 LOGIHOME OPTIMIZER")
st.caption("Plateforme pédagogique de pilotage du dernier kilomètre · Île-de-France")
st.info("Démonstrateur académique : les commandes et l'historique IA sont synthétiques. Les routes sont demandées au service routier OpenStreetMap/OSRM. Le trafic en temps réel et les restrictions réglementaires des véhicules ne sont pas garantis.")

with st.sidebar:
    st.header("Paramètres de la journée")
    n_vans = st.slider("Fourgons disponibles", 1, 8, 3)
    capacity = st.slider("Capacité par fourgon (commandes)", 1, 15, 6)
    st.divider()
    st.subheader("Profil du véhicule")
    gross_weight = st.number_input("PTAC (tonnes)", min_value=1.0, max_value=26.0, value=3.5, step=.1)
    height = st.number_input("Hauteur (m)", min_value=1.0, max_value=5.0, value=2.6, step=.1)
    width = st.number_input("Largeur (m)", min_value=1.0, max_value=3.0, value=2.1, step=.1)
    length = st.number_input("Longueur (m)", min_value=2.0, max_value=15.0, value=6.0, step=.1)
    adr = st.selectbox("Marchandise réglementée ADR ?", ["Non", "Oui", "À déterminer"])
    st.caption("Ces paramètres sont enregistrés pour le contexte de démonstration. OSRM utilise ici un profil routier voiture : il ne filtre pas les routes selon ces dimensions.")

orders = st.session_state.orders.copy()
pred = predict_duration(model, model_columns, orders)
baseline_means = history.groupby("produit")["duree_reelle_min"].mean()
baseline = orders["produit"].map(baseline_means).to_numpy()

tabs = st.tabs(["📊 Dashboard", "📦 Commandes", "🧭 Optimisation flotte", "📍 Itinéraire A → B", "🤖 Performance IA", "⚠️ Sécurité & restrictions"])

# ---------------- DASHBOARD ----------------
with tabs[0]:
    st.subheader("Vue de pilotage")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Commandes enregistrées", len(orders))
    c2.metric("Fourgons disponibles", n_vans)
    c3.metric("Capacité totale", n_vans * capacity)
    c4.metric("Interventions prédites", f"{pred.sum():.0f} min")
    if len(orders) > n_vans * capacity:
        st.warning(f"Capacité insuffisante : {len(orders)} commandes pour {n_vans*capacity} places disponibles.")
    left, right = st.columns(2)
    with left:
        st.markdown("**Commandes par type de produit**")
        st.bar_chart(orders["produit"].value_counts().rename("Commandes"))
    with right:
        st.markdown("**Commandes par ville (10 premières)**")
        st.bar_chart(orders["ville"].value_counts().head(10).rename("Commandes"))
    a, b = st.columns(2)
    with a:
        st.markdown("**Durée d'intervention prédite par commande**")
        chart = pd.DataFrame({"Durée prédite (min)": np.round(pred, 1)}, index=orders["commande"])
        st.bar_chart(chart)
    with b:
        st.markdown("**Répartition des commandes par créneau de début**")
        st.bar_chart(orders["debut_creneau"].value_counts().sort_index().rename("Commandes"))
    st.markdown("**Chaîne opérationnelle**")
    st.markdown("Commandes → prédiction IA du temps d'intervention → calcul des trajets routiers → répartition des véhicules → contrôle humain.")

# ---------------- ORDERS ----------------
with tabs[1]:
    st.subheader("Gestion des commandes")
    st.caption("Les commandes ajoutées ici restent disponibles pendant la session de démonstration.")
    with st.form("new_order_form", clear_on_submit=True):
        st.markdown("**Créer une commande**")
        address = st.text_input("Adresse complète de livraison", placeholder="12 rue de la République, Aulnay-sous-Bois, France")
        col1, col2, col3 = st.columns(3)
        product = col1.selectbox("Produit", PRODUCTS)
        floor = col2.number_input("Étage", min_value=0, max_value=30, value=0)
        elevator = col3.selectbox("Ascenseur", ["Oui", "Non"])
        col4, col5, col6 = st.columns(3)
        installation = col4.selectbox("Installation demandée", ["Non", "Oui"])
        start_slot = col5.selectbox("Début du créneau", [9, 10, 11, 13, 14, 15, 16])
        end_slot = col6.selectbox("Fin du créneau", [11, 12, 13, 14, 15, 16, 17, 18], index=5)
        submitted = st.form_submit_button("➕ Ajouter la commande", type="primary")
    if submitted:
        if not address.strip():
            st.error("Saisis une adresse avant d'ajouter la commande.")
        elif end_slot <= start_slot:
            st.error("La fin du créneau doit être postérieure au début.")
        else:
            try:
                with st.spinner("Recherche de l'adresse..."):
                    location = geocode_address(address.strip())
                if location is None:
                    st.error("Adresse introuvable. Essaie avec le numéro, la rue, la ville et le pays.")
                else:
                    new_row = {
                        "commande": f"LH-{st.session_state.next_order}",
                        "ville": location["label"].split(",")[0], "adresse": address.strip(),
                        "lat": location["lat"], "lon": location["lon"], "produit": product,
                        "etage": int(floor), "ascenseur": int(elevator == "Oui"),
                        "installation": int(installation == "Oui"),
                        "debut_creneau": int(start_slot), "fin_creneau": int(end_slot)
                    }
                    st.session_state.orders = pd.concat([st.session_state.orders, pd.DataFrame([new_row])], ignore_index=True)
                    st.session_state.next_order += 1
                    st.success(f'Commande {new_row["commande"]} ajoutée : {location["label"]}')
                    st.rerun()
            except Exception as exc:
                st.error(f"Le service de géocodage est momentanément indisponible : {exc}")
    current = st.session_state.orders.copy()
    current["Durée IA (min)"] = np.round(predict_duration(model, model_columns, current)).astype(int)
    current["Créneau"] = current.apply(lambda r: f'{int(r.debut_creneau):02d}:00–{int(r.fin_creneau):02d}:00', axis=1)
    st.dataframe(current[["commande", "adresse", "produit", "etage", "ascenseur", "installation", "Créneau", "Durée IA (min)"]],
                 use_container_width=True, hide_index=True)
    colx, coly = st.columns([1, 3])
    with colx:
        selected = st.selectbox("Commande à supprimer", current["commande"].tolist() if len(current) else [])
        if st.button("🗑️ Supprimer la commande", disabled=not len(current)):
            st.session_state.orders = st.session_state.orders[st.session_state.orders["commande"] != selected].reset_index(drop=True)
            st.rerun()
    with coly:
        csv = st.session_state.orders.to_csv(index=False).encode("utf-8-sig")
        st.download_button("⬇️ Exporter les commandes (CSV)", csv, "commandes_logihome.csv", "text/csv")

# ---------------- FLEET OPTIMIZATION ----------------
with tabs[2]:
    st.subheader("Optimisation des tournées sur le réseau routier")
    st.caption("Le calcul utilise les distances et durées routières renvoyées par OSRM. Les temps de circulation ne sont pas du trafic live.")
    current_orders = st.session_state.orders.copy()
    if current_orders.empty:
        st.warning("Ajoute au moins une commande dans l'onglet Commandes.")
    elif len(current_orders) > n_vans * capacity:
        st.warning(f"Capacité insuffisante : {len(current_orders)} commandes / {n_vans*capacity} places. Augmente la flotte ou la capacité.")
    else:
        current_pred = predict_duration(model, model_columns, current_orders)
        try:
            with st.spinner("Calcul des itinéraires routiers et des tournées..."):
                classic = build_road_routes(current_orders, baseline_means.reindex(current_orders["produit"]).to_numpy(), n_vans, capacity, optimized=False)
                smart = build_road_routes(current_orders, current_pred, n_vans, capacity, optimized=True)
            mc, ms = route_metrics(classic), route_metrics(smart)
            l, r = st.columns(2)
            with l:
                st.markdown("#### Organisation de référence")
                st.metric("Distance routière", f'{mc["km"]:.1f} km')
                st.metric("Retards estimés", mc["retards"])
                st.metric("Conduite estimée", f'{mc["conduite"]:.0f} min')
            with r:
                st.markdown("#### Organisation optimisée")
                st.metric("Distance routière", f'{ms["km"]:.1f} km', f'{ms["km"]-mc["km"]:+.1f} km')
                st.metric("Retards estimés", ms["retards"], f'{ms["retards"]-mc["retards"]:+d}')
                st.metric("Conduite estimée", f'{ms["conduite"]:.0f} min', f'{ms["conduite"]-mc["conduite"]:+.0f} min')
            st.markdown("#### Carte des itinéraires routiers")
            st_folium(make_map(routes=smart), width=None, height=520, use_container_width=True)
            st.markdown("#### Détail par véhicule")
            for route in smart:
                with st.expander(f'{route["vehicule"]} · {route["km"]:.1f} km · {route["retards"]} retard(s)'):
                    detail = pd.DataFrame(route["details"])
                    st.dataframe(detail[["commande", "ville", "produit", "duree", "debut_creneau", "fin_creneau"]],
                                 use_container_width=True, hide_index=True)
            st.caption("La comparaison utilise les mêmes commandes et des itinéraires routiers. La méthode optimisée est une heuristique de proximité routière, pas un solveur VRP industriel. Les résultats peuvent varier selon la disponibilité du service de routage.")
        except Exception as exc:
            st.error(f"Impossible d'obtenir les routes routières pour le moment : {exc}")
            st.info("Réessaie dans quelques instants. Le service OSRM public peut être temporairement limité ou indisponible.")

# ---------------- CUSTOM A-B ROUTE ----------------
with tabs[3]:
    st.subheader("Calculateur d'itinéraire personnalisé")
    st.write("Saisis un départ, une arrivée et, si besoin, des étapes intermédiaires. Le calcul suit le réseau routier.")
    with st.form("custom_route_form"):
        origin = st.text_input("Point A – départ", placeholder="Entrepôt LOGIHOME, Aulnay-sous-Bois, France")
        destination = st.text_input("Point B – arrivée", placeholder="Gare de Lyon, Paris, France")
        via_text = st.text_area("Étapes intermédiaires (une adresse par ligne, facultatif)", placeholder="Centre commercial O'Parinor, Aulnay-sous-Bois, France")
        vehicle_label = st.selectbox("Type de véhicule déclaré", ["Fourgon léger", "Fourgon grand volume", "Poids lourd"])
        calc_route = st.form_submit_button("🧭 Calculer le meilleur itinéraire disponible", type="primary")
    if calc_route:
        if not origin.strip() or not destination.strip():
            st.error("Les points A et B sont obligatoires.")
        else:
            try:
                addresses = [origin.strip()] + [x.strip() for x in via_text.splitlines() if x.strip()] + [destination.strip()]
                if len(addresses) > 10:
                    st.error("Limite de démonstration : 10 points maximum, départ et arrivée compris.")
                else:
                    with st.spinner("Localisation des adresses et calcul de l'itinéraire..."):
                        found = []
                        for addr in addresses:
                            point = geocode_address(addr)
                            if point is None:
                                raise ValueError(f"Adresse introuvable : {addr}")
                            found.append(point)
                        coords = tuple((p["lon"], p["lat"]) for p in found)
                        road = osrm_route(coords)
                    st.session_state.custom_route_result = {"road": road, "points": found, "addresses": addresses, "vehicle": vehicle_label}
            except Exception as exc:
                st.error(f"Le calcul n'a pas abouti : {exc}")
    result = st.session_state.get("custom_route_result")
    if result:
        road = result["road"]
        a, b, c = st.columns(3)
        a.metric("Distance routière", f'{road["distance_km"]:.1f} km')
        b.metric("Temps de conduite estimé", f'{road["duration_min"]:.0f} min')
        c.metric("Étapes", len(result["points"]))
        marks = []
        for i, p in enumerate(result["points"]):
            color = "green" if i == 0 else ("red" if i == len(result["points"])-1 else "orange")
            marks.append((f'{i+1}. {result["addresses"][i]}', p["lat"], p["lon"], color))
        st_folium(make_map(single_geometry=road["geometry"], markers=marks), width=None, height=480, use_container_width=True)
        st.warning(f'Profil sélectionné : {result["vehicle"]}. Le moteur public OSRM utilisé ici calcule un itinéraire voiture standard : il ne garantit pas la compatibilité avec le gabarit ou le poids du véhicule.')

# ---------------- AI PERFORMANCE ----------------
with tabs[4]:
    st.subheader("Performance du modèle prédictif")
    test = history.sample(frac=.25, random_state=42)
    train = history.drop(test.index)
    X_train = pd.get_dummies(train[["produit", "etage", "ascenseur", "installation"]], columns=["produit"])
    X_test = pd.get_dummies(test[["produit", "etage", "ascenseur", "installation"]], columns=["produit"]).reindex(columns=X_train.columns, fill_value=0)
    eval_model = RandomForestRegressor(n_estimators=160, random_state=11, min_samples_leaf=2)
    eval_model.fit(X_train, train["duree_reelle_min"])
    pred_test = eval_model.predict(X_test)
    mean_test = test["produit"].map(train.groupby("produit")["duree_reelle_min"].mean())
    mae_model = mean_absolute_error(test["duree_reelle_min"], pred_test)
    mae_base = mean_absolute_error(test["duree_reelle_min"], mean_test)
    c1, c2, c3 = st.columns(3)
    c1.metric("MAE modèle Random Forest", f"{mae_model:.1f} min")
    c2.metric("MAE moyenne par produit", f"{mae_base:.1f} min")
    c3.metric("Historique synthétique", f"{len(history)} livraisons")
    compare = pd.DataFrame({"Durée réelle simulée": test["duree_reelle_min"].to_numpy(),
                            "Prédiction IA": pred_test})
    st.markdown("**Comparaison des durées réelles simulées et prédites**")
    st.line_chart(compare.reset_index(drop=True))
    errors = pd.DataFrame({"Erreur absolue modèle": np.abs(test["duree_reelle_min"].to_numpy()-pred_test),
                           "Erreur absolue référence": np.abs(test["duree_reelle_min"].to_numpy()-mean_test.to_numpy())})
    st.bar_chart(errors.mean().rename("Erreur moyenne (min)"))
    st.caption("Les performances sont mesurées sur un jeu de test synthétique généré par le programme. Elles ne démontrent pas la précision du modèle dans une entreprise réelle.")

# ---------------- RESTRICTIONS ----------------
with tabs[5]:
    st.subheader("Contrôle des contraintes véhicule et de circulation")
    st.warning("État actuel : les restrictions réglementaires ne sont PAS vérifiées automatiquement par le moteur de routage de cette démonstration.")
    st.markdown("**Profil saisi dans la barre latérale**")
    st.table(pd.DataFrame([
        {"Paramètre": "PTAC déclaré", "Valeur": f"{gross_weight:.1f} t", "Contrôle routier": "Non vérifié"},
        {"Paramètre": "Hauteur déclarée", "Valeur": f"{height:.2f} m", "Contrôle routier": "Non vérifié"},
        {"Paramètre": "Largeur déclarée", "Valeur": f"{width:.2f} m", "Contrôle routier": "Non vérifié"},
        {"Paramètre": "Longueur déclarée", "Valeur": f"{length:.2f} m", "Contrôle routier": "Non vérifié"},
        {"Paramètre": "Marchandise ADR", "Valeur": adr, "Contrôle routier": "Non vérifié"}
    ]))
    st.markdown("**Restrictions à contrôler avant toute utilisation opérationnelle**")
    checks = [
        "Limites de tonnage et de PTAC sur les ponts et routes",
        "Hauteur et largeur maximales des tunnels et ouvrages",
        "Longueur et gabarit autorisés sur les voies",
        "Zones à faibles émissions (ZFE) et règles Crit'Air",
        "Restrictions horaires de livraison et accès locaux",
        "Interdictions liées aux marchandises dangereuses (ADR)",
        "Travaux, fermetures temporaires et circulation"
    ]
    for item in checks:
        st.checkbox(item, key="restriction_" + str(checks.index(item)))
    st.error("Ne considère jamais une route affichée comme autorisée pour le véhicule tant qu'un moteur poids lourd spécialisé et des données réglementaires à jour n'ont pas confirmé les restrictions.")
    st.markdown("Pour une version réellement adaptée aux fourgons et poids lourds, il faudra connecter un fournisseur de routage avec profils véhicules (dimensions, poids, matières réglementées) et souscrire si nécessaire à son API. Les contrôles devront aussi tenir compte des arrêtés et restrictions locales.")

st.divider()
st.caption("LOGIHOME OPTIMIZER · Prototype académique V2 · Données de démonstration · Validation humaine obligatoire")


import streamlit as st
import pandas as pd
import numpy as np
from math import radians, sin, cos, sqrt, atan2
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import folium
from streamlit_folium import st_folium

st.set_page_config(page_title="LOGIHOME OPTIMIZER", page_icon="🚚", layout="wide")

# -----------------------------
# Données fictives et paramètres
# -----------------------------
WAREHOUSE = {"name": "Entrepôt LOGIHOME", "lat": 48.953, "lon": 2.463}
PRODUCTS = ["Lave-linge", "Réfrigérateur", "Lave-vaisselle", "Téléviseur", "Four"]
PRODUCT_BASE = {"Lave-linge": 38, "Réfrigérateur": 48, "Lave-vaisselle": 32, "Téléviseur": 18, "Four": 27}

@st.cache_data
def make_history(n=360, seed=7):
    rng = np.random.default_rng(seed)
    products = rng.choice(PRODUCTS, n)
    floors = rng.integers(0, 7, n)
    elevator = rng.choice([0, 1], n, p=[0.35, 0.65])
    install = rng.choice([0, 1], n, p=[0.55, 0.45])
    bulky = np.isin(products, ["Lave-linge", "Réfrigérateur"])
    duration = np.array([PRODUCT_BASE[p] for p in products], dtype=float)
    duration += floors * np.where(elevator == 1, 1.4, 4.2)
    duration += install * 17 + bulky * 5
    duration += rng.normal(0, 5, n)
    duration = np.clip(duration, 8, None)
    return pd.DataFrame({
        "produit": products, "etage": floors, "ascenseur": elevator,
        "installation": install, "duree_reelle_min": np.round(duration, 1)
    })

def haversine(a, b):
    r = 6371
    lat1, lon1 = radians(a[0]), radians(a[1])
    lat2, lon2 = radians(b[0]), radians(b[1])
    dlat, dlon = lat2-lat1, lon2-lon1
    h = sin(dlat/2)**2 + cos(lat1)*cos(lat2)*sin(dlon/2)**2
    return 2*r*atan2(sqrt(h), sqrt(1-h))

def travel_minutes(a, b, speed=28):
    return haversine(a, b) / speed * 60 + 5  # marge urbaine illustrative

@st.cache_resource
def train_model():
    hist = make_history()
    X = pd.get_dummies(hist[["produit", "etage", "ascenseur", "installation"]], columns=["produit"])
    model = RandomForestRegressor(n_estimators=140, random_state=11, min_samples_leaf=2)
    model.fit(X, hist["duree_reelle_min"])
    return model, list(X.columns), hist

def predict_duration(model, columns, orders):
    X = pd.get_dummies(orders[["produit", "etage", "ascenseur", "installation"]], columns=["produit"])
    X = X.reindex(columns=columns, fill_value=0)
    return model.predict(X)

def make_orders(n=15, seed=23):
    rng = np.random.default_rng(seed)
    # Points fictifs répartis autour du nord-est parisien
    towns = [
        ("Aulnay-sous-Bois", 48.938, 2.490), ("Le Blanc-Mesnil", 48.938, 2.461),
        ("Drancy", 48.925, 2.445), ("Bondy", 48.902, 2.482),
        ("Sevran", 48.933, 2.529), ("Livry-Gargan", 48.919, 2.536),
        ("Villepinte", 48.962, 2.542), ("Tremblay-en-France", 48.987, 2.568),
        ("Gonesse", 48.986, 2.448), ("Gagny", 48.883, 2.537),
        ("Noisy-le-Sec", 48.891, 2.459), ("Rosny-sous-Bois", 48.870, 2.486),
        ("Pantin", 48.895, 2.402), ("Bobigny", 48.910, 2.439),
        ("Montfermeil", 48.898, 2.563), ("Clichy-sous-Bois", 48.910, 2.553)
    ]
    chosen = rng.choice(len(towns), n, replace=False)
    rows = []
    for i, idx in enumerate(chosen, 1):
        town, lat, lon = towns[idx]
        rows.append({
            "commande": f"LH-{1000+i}", "ville": town,
            "lat": lat + rng.normal(0, .003), "lon": lon + rng.normal(0, .003),
            "produit": rng.choice(PRODUCTS),
            "etage": int(rng.integers(0, 7)),
            "ascenseur": int(rng.choice([0, 1], p=[.35, .65])),
            "installation": int(rng.choice([0, 1], p=[.55, .45])),
            "debut_creneau": int(rng.choice([9, 10, 11, 13, 14, 15])),
            "fin_creneau":  int(rng.choice([11, 12, 13, 15, 16, 17, 18]))
        })
    df = pd.DataFrame(rows)
    df["fin_creneau"] = np.maximum(df["fin_creneau"], df["debut_creneau"] + 2)
    return df

def build_routes(orders, durations, n_vehicles=3, capacity=6, optimized=True):
    # Heuristique pédagogique : répartition équilibrée puis voisin le plus proche.
    work = orders.copy().reset_index(drop=True)
    work["duree"] = np.asarray(durations)
    if optimized:
        # Regroupement initial par proximité du dépôt puis répartition équilibrée
        work["distance_depot"] = work.apply(
            lambda r: haversine((WAREHOUSE["lat"], WAREHOUSE["lon"]), (r.lat, r.lon)), axis=1)
        work = work.sort_values(["debut_creneau", "distance_depot"]).reset_index(drop=True)
    else:
        work = work.sort_values("commande").reset_index(drop=True)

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

    results = []
    for v, stops in enumerate(groups, 1):
        if not stops:
            continue
        if optimized:
            ordered = []
            remaining = stops[:]
            current = (WAREHOUSE["lat"], WAREHOUSE["lon"])
            while remaining:
                nxt = min(remaining, key=lambda x: haversine(current, (x["lat"], x["lon"])))
                ordered.append(nxt)
                current = (nxt["lat"], nxt["lon"])
                remaining.remove(nxt)
        else:
            ordered = stops

        current = (WAREHOUSE["lat"], WAREHOUSE["lon"])
        elapsed = 8 * 60
        km = 0
        late = 0
        details = []
        for stop in ordered:
            dest = (stop["lat"], stop["lon"])
            dist = haversine(current, dest)
            drive = travel_minutes(current, dest)
            km += dist
            arrival = elapsed + drive
            start = stop["debut_creneau"] * 60
            finish = stop["fin_creneau"] * 60
            service_start = max(arrival, start)
            if service_start > finish:
                late += 1
            departure = service_start + stop["duree"]
            details.append({**stop, "vehicule": f"Fourgon {v}", "arrivee": arrival,
                            "debut_service": service_start, "depart": departure})
            elapsed = departure
            current = dest
        km += haversine(current, (WAREHOUSE["lat"], WAREHOUSE["lon"]))
        results.append({"vehicule": f"Fourgon {v}", "km": km, "fin_min": elapsed,
                        "retards": late, "details": details})
    return results

def metrics(routes):
    return {
        "km": sum(r["km"] for r in routes),
        "retards": sum(r["retards"] for r in routes),
        "vehicules": len(routes),
        "duree": max([r["fin_min"] for r in routes], default=8*60) - 8*60
    }

model, model_columns, history = train_model()

st.title("🚚 LOGIHOME OPTIMIZER")
st.caption("Prototype pédagogique de prédiction des durées de livraison et d'aide à l'optimisation des tournées")
st.info("Toutes les données de cette démonstration sont fictives. Les résultats illustrent le fonctionnement du prototype et ne constituent pas des performances opérationnelles réelles.")

with st.sidebar:
    st.header("Paramètres de la journée")
    n_orders = st.slider("Nombre de commandes", 6, 24, 15)
    n_vans = st.slider("Nombre de fourgons", 1, 5, 3)
    capacity = st.slider("Capacité (commandes / fourgon)", 3, 12, 6)
    speed = st.slider("Vitesse moyenne illustrative (km/h)", 15, 45, 28)
    st.caption("La vitesse est une hypothèse simplifiée. Le prototype ne consulte pas le trafic en temps réel.")

orders = make_orders(n_orders)
# Calcul prédictif
pred = predict_duration(model, model_columns, orders)
# Référence simple : moyenne historique par produit
means = history.groupby("produit")["duree_reelle_min"].mean()
baseline = orders["produit"].map(means).to_numpy()

# Durées réelles de simulation, utilisées uniquement pour évaluer les scénarios
rng = np.random.default_rng(2026)
actual = np.clip(pred + rng.normal(0, 5, len(pred)), 8, None)

tab1, tab2, tab3, tab4 = st.tabs(["Vue d'ensemble", "Commandes", "Optimisation", "Performance du modèle"])

with tab1:
    c1, c2, c3 = st.columns(3)
    c1.metric("Commandes du jour", n_orders)
    c2.metric("Flotte disponible", n_vans)
    c3.metric("Capacité totale", n_vans * capacity)
    st.subheader("Chaîne de traitement")
    st.markdown("**Commandes → prédiction IA des durées d'intervention → optimisation des tournées → validation par le responsable transport.**")
    st.write("Entrepôt de départ :", WAREHOUSE["name"], "— zone fictive de Garonor / Aulnay-sous-Bois.")
    st.dataframe(orders[["commande", "ville", "produit", "etage", "ascenseur", "installation",
                        "debut_creneau", "fin_creneau"]], use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Commandes à livrer")
    view = orders.copy()
    view["Durée prédite (min)"] = np.round(pred).astype(int)
    view["Durée moyenne simple (min)"] = np.round(baseline).astype(int)
    view["Créneau"] = view.apply(lambda r: f'{r.debut_creneau:02d}:00–{r.fin_creneau:02d}:00', axis=1)
    st.dataframe(view[["commande", "ville", "produit", "etage", "ascenseur", "installation",
                       "Créneau", "Durée prédite (min)", "Durée moyenne simple (min)"]],
                 use_container_width=True, hide_index=True)
    st.caption("Le modèle apprend à partir d'un historique synthétique de 360 livraisons générées pour la démonstration.")

with tab3:
    st.subheader("Comparer les tournées")
    if n_orders > n_vans * capacity:
        st.warning(f"La capacité totale est insuffisante : {n_orders} commandes pour {n_vans*capacity} places. Augmentez la flotte ou sa capacité.")
    else:
        # vitesse paramétrable : fonction de déplacement ajustée localement
        old_travel = globals()["travel_minutes"]
        globals()["travel_minutes"] = lambda a, b, speed=speed: haversine(a, b) / speed * 60 + 5
        manual = build_routes(orders, baseline, n_vans, capacity, optimized=False)
        smart = build_routes(orders, pred, n_vans, capacity, optimized=True)
        globals()["travel_minutes"] = old_travel
        m1, m2 = metrics(manual), metrics(smart)
        left, right = st.columns(2)
        with left:
            st.markdown("#### Sans IA – méthode simple")
            st.metric("Distance totale", f'{m1["km"]:.1f} km')
            st.metric("Retards de créneau", m1["retards"])
            st.metric("Durée de la journée", f'{m1["duree"]:.0f} min')
        with right:
            st.markdown("#### Avec IA – prédiction + optimisation")
            st.metric("Distance totale", f'{m2["km"]:.1f} km', f'{m2["km"]-m1["km"]:.1f} km')
            st.metric("Retards de créneau", m2["retards"], f'{m2["retards"]-m1["retards"]}')
            st.metric("Durée de la journée", f'{m2["duree"]:.0f} min', f'{m2["duree"]-m1["duree"]:.0f} min')
        st.markdown("#### Carte des tournées optimisées")
        fmap = folium.Map(location=[WAREHOUSE["lat"], WAREHOUSE["lon"]], zoom_start=10, control_scale=True)
        folium.Marker([WAREHOUSE["lat"], WAREHOUSE["lon"]], tooltip="Entrepôt LOGIHOME",
                      icon=folium.Icon(color="black", icon="home")).add_to(fmap)
        colors = ["blue", "green", "purple", "orange", "red"]
        for i, route in enumerate(smart):
            coords = [[WAREHOUSE["lat"], WAREHOUSE["lon"]]]
            for j, stop in enumerate(route["details"], 1):
                coords.append([stop["lat"], stop["lon"]])
                folium.Marker([stop["lat"], stop["lon"]],
                              tooltip=f'{route["vehicule"]} – {stop["commande"]} – {stop["ville"]}',
                              popup=f'{stop["commande"]} | {stop["produit"]} | durée prédite : {stop["duree"]:.0f} min',
                              icon=folium.DivIcon(html=f'<div style="font-size:12px;font-weight:bold;color:white;background:{colors[i%len(colors)]};border-radius:50%;width:24px;height:24px;text-align:center;line-height:24px">{j}</div>')).add_to(fmap)
            coords.append([WAREHOUSE["lat"], WAREHOUSE["lon"]])
            folium.PolyLine(coords, color=colors[i%len(colors)], weight=4, opacity=.75,
                            tooltip=route["vehicule"]).add_to(fmap)
        st_folium(fmap, width=None, height=470, use_container_width=True)
        st.markdown("#### Détail des tournées")
        for route in smart:
            with st.expander(f'{route["vehicule"]} – {route["km"]:.1f} km – {route["retards"]} retard(s)'):
                st.dataframe(pd.DataFrame(route["details"])[["commande", "ville", "produit", "duree"]],
                             use_container_width=True, hide_index=True)
        st.caption("Comparaison illustrative : la méthode dite « sans IA » utilise une durée moyenne par produit et l'ordre des commandes. Le scénario intelligent combine les durées prédites avec une heuristique de proximité. Ce n'est pas un solveur industriel de tournées.")

with tab4:
    st.subheader("Évaluation de la prédiction")
    # Split déterministe train/test sur données historiques
    test = history.sample(frac=0.25, random_state=42)
    train = history.drop(test.index)
    X_train = pd.get_dummies(train[["produit", "etage", "ascenseur", "installation"]], columns=["produit"])
    X_test = pd.get_dummies(test[["produit", "etage", "ascenseur", "installation"]], columns=["produit"]).reindex(columns=X_train.columns, fill_value=0)
    evaluation_model = RandomForestRegressor(n_estimators=140, random_state=11, min_samples_leaf=2)
    evaluation_model.fit(X_train, train["duree_reelle_min"])
    p_model = evaluation_model.predict(X_test)
    p_mean = test["produit"].map(train.groupby("produit")["duree_reelle_min"].mean())
    mae_model = mean_absolute_error(test["duree_reelle_min"], p_model)
    mae_mean = mean_absolute_error(test["duree_reelle_min"], p_mean)
    a, b = st.columns(2)
    a.metric("Erreur absolue moyenne – modèle IA", f"{mae_model:.1f} min")
    b.metric("Erreur absolue moyenne – moyenne produit", f"{mae_mean:.1f} min")
    st.write("L'erreur absolue moyenne (MAE) mesure l'écart moyen entre les durées prédites et les durées simulées dans le jeu de test.")
    st.caption("Évaluation sur données synthétiques générées. Elle ne prouve pas les performances sur de vraies livraisons. Un pilote réel nécessiterait un historique fiable horodaté.")

st.divider()
st.caption("LOGIHOME OPTIMIZER – Prototype académique | Décision finale toujours validée par un responsable humain.")

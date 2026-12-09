import streamlit as st, pandas as pd, numpy as np, requests, folium, plotly.express as px
from streamlit_folium import st_folium
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from math import radians,sin,cos,sqrt,atan2

st.set_page_config(page_title='LOGIHOME OPTIMIZER',page_icon='🚚',layout='wide')
st.markdown('<style>\n.block-container{padding-top:1rem;padding-bottom:2.5rem;max-width:1500px}\n[data-testid="stMetric"]{background:linear-gradient(145deg,rgba(30,41,59,.85),rgba(15,23,42,.65));border:1px solid rgba(148,163,184,.18);padding:16px 18px;border-radius:16px;box-shadow:0 8px 24px rgba(0,0,0,.12)}\n[data-testid="stMetricLabel"]{font-size:.82rem;letter-spacing:.03em}\n[data-testid="stMetricValue"]{font-weight:750}\n.stTabs [data-baseweb="tab-list"]{gap:8px;border-bottom:1px solid rgba(148,163,184,.18)}\n.stTabs [data-baseweb="tab"]{background:rgba(100,116,139,.08);border-radius:10px 10px 0 0;padding:10px 16px}\n.stButton>button[kind="primary"]{border-radius:10px;font-weight:700;box-shadow:0 5px 16px rgba(220,38,38,.18)}\ndiv[data-testid="stForm"]{border:1px solid rgba(148,163,184,.22);border-radius:16px;padding:20px;background:rgba(100,116,139,.035)}\n[data-testid="stDataFrame"]{border:1px solid rgba(148,163,184,.16);border-radius:12px;overflow:hidden}\n.hero{padding:22px 26px;border-radius:18px;background:linear-gradient(115deg,#111827 0%,#1e3a5f 55%,#164e63 100%);border:1px solid rgba(148,163,184,.2);margin-bottom:18px}\n.hero h1{font-size:2rem;margin:0;color:white}.hero p{margin:6px 0 0;color:#cbd5e1}\n.section-kicker{font-size:.75rem;text-transform:uppercase;letter-spacing:.12em;color:#94a3b8;font-weight:700}\n</style>',unsafe_allow_html=True)
DEPOT=['Garonor (localisation provisoire)',48.953,2.463]
PRODUCTS=['Lave-linge','Réfrigérateur','Lave-vaisselle','Téléviseur','Four']
BASE={'Lave-linge':38,'Réfrigérateur':48,'Lave-vaisselle':32,'Téléviseur':18,'Four':27}
TOWNS=[('Aulnay-sous-Bois',48.938,2.490),('Le Blanc-Mesnil',48.938,2.461),('Drancy',48.925,2.445),('Bondy',48.902,2.482),('Sevran',48.933,2.529),('Livry-Gargan',48.919,2.536),('Villepinte',48.962,2.542),('Tremblay-en-France',48.987,2.568),('Gonesse',48.986,2.448),('Gagny',48.883,2.537),('Noisy-le-Sec',48.891,2.459),('Rosny-sous-Bois',48.870,2.486),('Pantin',48.895,2.402),('Bobigny',48.910,2.439),('Montfermeil',48.898,2.563),('Clichy-sous-Bois',48.910,2.553),('Paris 19e',48.882,2.382),('Saint-Denis',48.936,2.357),('Aubervilliers',48.914,2.383),('Épinay-sur-Seine',48.956,2.315),('Argenteuil',48.947,2.247),('Montreuil',48.863,2.448),('Vincennes',48.847,2.439),('Créteil',48.790,2.455),('Noisy-le-Grand',48.849,2.552),('Chelles',48.881,2.600),('Roissy-en-France',49.004,2.518),('Mitry-Mory',48.984,2.613),('Neuilly-sur-Marne',48.862,2.548),('Cormeilles-en-Parisis',48.971,2.202)]

def hav(a,b):
 r=6371;p1,p2=radians(a[0]),radians(b[0]);dp=radians(b[0]-a[0]);dl=radians(b[1]-a[1]);h=sin(dp/2)**2+cos(p1)*cos(p2)*sin(dl/2)**2;return 2*r*atan2(sqrt(h),sqrt(1-h))
@st.cache_data
def history(n=500):
 r=np.random.default_rng(17);p=r.choice(PRODUCTS,n);f=r.integers(0,8,n);e=r.choice([0,1],n,p=[.35,.65]);i=r.choice([0,1],n,p=[.55,.45]);d=np.array([BASE[x] for x in p],float)+f*np.where(e==1,1.5,4)+i*17+np.isin(p,['Lave-linge','Réfrigérateur'])*5+r.normal(0,6,n)
 return pd.DataFrame({'produit':p,'etage':f,'ascenseur':e,'installation':i,'duree':np.clip(d,8,None)})
@st.cache_resource
def model_train():
 h=history();x=pd.get_dummies(h[['produit','etage','ascenseur','installation']],columns=['produit']);m=RandomForestRegressor(n_estimators=150,random_state=42,min_samples_leaf=2).fit(x,h.duree);return m,list(x.columns),h
MODEL,COLS,HIST=model_train()
def predict(df):
 x=pd.get_dummies(df[['produit','etage','ascenseur','installation']],columns=['produit']).reindex(columns=COLS,fill_value=0);return MODEL.predict(x)
def demo(n=24):
 r=np.random.default_rng(22);rows=[]
 for i in range(n):
  town,lat,lon=TOWNS[i%len(TOWNS)];start=int(r.choice([9,10,11,13,14,15]));rows.append({'Commande':f'LH-{1001+i}','Ville':town,'Latitude':lat+r.normal(0,.002),'Longitude':lon+r.normal(0,.002),'Produit':r.choice(PRODUCTS),'Étage':int(r.integers(0,7)),'Ascenseur':int(r.choice([0,1])),'Installation':int(r.choice([0,1])),'Début créneau':start,'Fin créneau':start+2})
 return pd.DataFrame(rows)
def geocode(q):
 r=requests.get('https://nominatim.openstreetmap.org/search',params={'q':q,'format':'jsonv2','limit':1,'countrycodes':'fr'},headers={'User-Agent':'LOGIHOME-academic-prototype/2.0'},timeout=20);r.raise_for_status();d=r.json()
 if not d: raise ValueError('Adresse introuvable. Ajoute la commune ou le code postal.')
 return float(d[0]['lat']),float(d[0]['lon']),d[0].get('display_name',q)

def osrm_route(points):
 cs=';'.join(f'{lon},{lat}' for lat,lon in points)
 url=f'https://router.project-osrm.org/route/v1/driving/{cs}'
 params={'overview':'full','geometries':'geojson','steps':'true'}
 r=requests.get(url,params=params,timeout=35);r.raise_for_status();d=r.json()
 if d.get('code')!='Ok':raise ValueError(d.get('message','Aucun itinéraire routier trouvé'))
 return d['routes'][0]

def osrm_optimized_trip(points):
 # Le dépôt est toujours le premier point et reste fixe comme origine.
 cs=';'.join(f'{lon},{lat}' for lat,lon in points)
 url=f'https://router.project-osrm.org/trip/v1/driving/{cs}'
 params={'overview':'full','geometries':'geojson','steps':'true',
         'roundtrip':'false','source':'first','destination':'any'}
 r=requests.get(url,params=params,timeout=40);r.raise_for_status();d=r.json()
 if d.get('code')!='Ok':raise ValueError(d.get('message','Aucune tournée optimisée trouvée'))
 waypoints=d.get('waypoints',[])
 order=sorted(range(len(waypoints)),key=lambda i:waypoints[i].get('waypoint_index',i))
 if not order or order[0] != 0:
  raise ValueError("Le moteur n'a pas conservé le dépôt comme origine.")
 return d['trips'][0],order

def route_trace(stops, mode='optimized'):
 # Produit une trace détaillée : chaque segment va du dépôt/client précédent au client courant.
 if mode=='optimized' and len(stops)>1:
  pts=[(DEPOT[1],DEPOT[2])]+[(float(s['Latitude']),float(s['Longitude'])) for s in stops]
  route,order=osrm_optimized_trip(pts)
  ordered=[stops[idx-1] for idx in order if idx>0 and idx-1 < len(stops)]
  if len(ordered)!=len(stops):
   raise ValueError("Ordre de visite incomplet retourné par le moteur routier.")
 else:
  ordered=list(stops)
  pts=[(DEPOT[1],DEPOT[2])]+[(float(s['Latitude']),float(s['Longitude'])) for s in ordered]
  route=osrm_route(pts)
 # Calcul de chaque tronçon pour associer une distance/ETA au client desservi.
 legs=[]
 previous=(DEPOT[1],DEPOT[2])
 for position,stop in enumerate(ordered,1):
  current=(float(stop['Latitude']),float(stop['Longitude']))
  leg=osrm_route([previous,current])
  legs.append({'order':position,'stop':stop,'from': 'Entrepôt LOGIHOME' if position==1 else ordered[position-2]['Commande'],
               'km':leg['distance']/1000,'min':leg['duration']/60,
               'geometry':leg['geometry']['coordinates']})
  previous=current
 return {'route':route,'stops':ordered,'legs':legs,
         'km':route['distance']/1000,'min':route['duration']/60}

def route_map(results, show_legs=False):
 m=folium.Map(location=[DEPOT[1],DEPOT[2]],zoom_start=10,control_scale=True)
 folium.Marker([DEPOT[1],DEPOT[2]],tooltip='DÉPART OBLIGATOIRE · Entrepôt LOGIHOME',
               icon=folium.Icon(color='black',icon='home')).add_to(m)
 colors=['#2563eb','#16a34a','#9333ea','#ea580c','#dc2626','#0891b2','#a21caf']
 for i,x in enumerate(results):
  color=colors[i%len(colors)]
  if show_legs and x.get('legs'):
   for leg in x['legs']:
    co=[(lat,lon) for lon,lat in leg['geometry']]
    folium.PolyLine(co,color=color,weight=5,opacity=.82,
                    tooltip=f"{x['name']} · {leg['stop']['Commande']} · {leg['km']:.1f} km").add_to(m)
  else:
   co=[(lat,lon) for lon,lat in x['route']['geometry']['coordinates']]
   folium.PolyLine(co,color=color,weight=5,opacity=.82,tooltip=x['name']).add_to(m)
  for j,s in enumerate(x['stops'],1):
   folium.Marker([s['Latitude'],s['Longitude']],
    tooltip=f"{x['name']} · arrêt {j} · {s['Commande']} · {s['Ville']}",
    popup=f"<b>{s['Commande']}</b><br>{s['Ville']}<br>{s['Produit']}",
    icon=folium.DivIcon(html=f'<div style="background:{color};color:white;border:2px solid white;border-radius:50%;width:25px;height:25px;text-align:center;line-height:21px;font-weight:bold">{j}</div>')).add_to(m)
 return m

if 'depot_address' not in st.session_state:st.session_state.depot_address='Garonor, 93600 Aulnay-sous-Bois, France'
if 'depot_validated' not in st.session_state:st.session_state.depot_validated=False
if 'depot_coords' not in st.session_state:st.session_state.depot_coords=(48.953,2.463)
DEPOT[1],DEPOT[2]=st.session_state.depot_coords
if 'orders' not in st.session_state:st.session_state.orders=demo()
if 'routes' not in st.session_state:st.session_state.routes=[]
if 'simple_routes' not in st.session_state:st.session_state.simple_routes=[]
if 'optimized_routes' not in st.session_state:st.session_state.optimized_routes=[]
st.markdown('<div class="hero"><div class="section-kicker">SMART LAST-MILE MANAGEMENT</div><h1>🚚 LOGIHOME OPTIMIZER</h1><p>Planifier · Optimiser · Piloter les opérations du dernier kilomètre</p></div>',unsafe_allow_html=True)
st.warning('Prototype académique : commandes et historiques fictifs. Itinéraires routiers calculés via OSRM/OpenStreetMap. Pas de trafic temps réel ni de certification réglementaire véhicule.')
with st.sidebar:
 st.header('📍 Entrepôt de départ')
 st.text_input('Adresse du dépôt',key='depot_address',help='Saisis l’adresse complète : numéro, voie, code postal et commune.')
 if st.button('Vérifier / localiser le dépôt',use_container_width=True):
  try:
   _lat,_lon,_label=geocode(st.session_state.depot_address)
   DEPOT[0]=_label;DEPOT[1]=_lat;DEPOT[2]=_lon;st.session_state.depot_coords=(_lat,_lon);st.session_state.depot_validated=True
   st.success(f'Dépôt localisé : {_lat:.5f}, {_lon:.5f}')
  except Exception as _e:st.session_state.depot_validated=False;st.error(f'Adresse non reconnue : {_e}')
 if st.session_state.depot_validated:st.caption('🟢 Adresse vérifiée pour cette session')
 else:st.caption('🟠 Localisation provisoire : vérifie l’adresse exacte avant de calculer les tournées.')
 st.divider()
 st.header('⚙️ Paramètres de la journée');vans=st.number_input('Nombre de fourgons',1,15,5);cap=st.number_input('Capacité par fourgon (commandes)',1,30,6);st.divider();st.subheader('Profil véhicule');weight=st.number_input('PTAC (tonnes)',.5,40.,3.5,.1);height=st.number_input('Hauteur (m)',1.,5.,2.7,.1);width=st.number_input('Largeur (m)',1.,3.,2.1,.1);length=st.number_input('Longueur (m)',2.,20.,5.5,.1);cargo=st.selectbox('Marchandises',['Électroménager courant','Marchandises réglementées / ADR'])
tabs=st.tabs(['📊 Dashboard','📦 Commandes','🧭 Optimisation flotte','🧾 Traçabilité fourgons','⚖️ Avant / Après optimisation','📍 Itinéraire A → B','🤖 Performance IA','⚠️ Sécurité & restrictions'])
with tabs[0]:
 o=st.session_state.orders;dur=predict(o.rename(columns={'Produit':'produit','Étage':'etage','Ascenseur':'ascenseur','Installation':'installation'}));a,b,c,d=st.columns(4);a.metric('Commandes à livrer',len(o),delta='Volume du jour');b.metric('Fourgons disponibles',vans,delta='Flotte mobilisable');c.metric('Capacité totale',vans*cap,delta=f'{max(0,vans*cap-len(o))} places restantes',delta_color='normal' if vans*cap>=len(o) else 'inverse');d.metric('Intervention moyenne',f'{np.mean(dur):.0f} min',delta='Estimation IA')
 l,r=st.columns(2)
 with l:st.subheader('Mix des produits');_prod=o['Produit'].value_counts().rename_axis('Produit').reset_index(name='Commandes');st.plotly_chart(px.bar(_prod,x='Produit',y='Commandes',color='Produit',color_discrete_sequence=['#16a34a','#0ea5e9','#f59e0b','#8b5cf6','#ef4444']),use_container_width=True)
 with r:st.subheader('Répartition géographique');st.plotly_chart(px.pie(o['Ville'].value_counts().head(10).rename_axis('Commune').reset_index(name='Commandes'),names='Commune',values='Commandes',hole=.48,color_discrete_sequence=['#16a34a','#0ea5e9','#f59e0b','#8b5cf6','#ef4444','#14b8a6','#f97316','#64748b']),use_container_width=True)
 q=o[['Commande','Ville','Produit']].copy();q['Durée prédite (min)']=np.round(dur);st.subheader('Durées d’intervention prédites');st.plotly_chart(px.bar(q,x='Commande',y='Durée prédite (min)',color='Produit',hover_data=['Ville'],color_discrete_sequence=['#16a34a','#0ea5e9','#f59e0b','#8b5cf6','#ef4444']),use_container_width=True)
 st.subheader('État de charge de la flotte')
 _fill=min(100,round(len(o)/(vans*cap)*100)) if vans*cap else 0
 _status='🟢 Capacité suffisante' if len(o)<=vans*cap else '🔴 Capacité dépassée'
 st.progress(_fill/100,text=f'{_status} · {_fill}% de capacité utilisée')
with tabs[1]:
 st.subheader('Créer une commande');
 with st.form('add',clear_on_submit=True):
  addr=st.text_input('Adresse / commune',placeholder='Aulnay-sous-Bois');p=st.selectbox('Produit',PRODUCTS);fl=st.number_input('Étage',0,30,0);el=st.selectbox('Ascenseur',['Oui','Non']);ins=st.selectbox('Installation',['Oui','Non']);start=st.selectbox('Début créneau',['09:00','10:00','11:00','13:00','14:00','15:00','16:00']);end=st.selectbox('Fin créneau',['11:00','12:00','13:00','15:00','16:00','17:00','18:00']);submit=st.form_submit_button('Géocoder et ajouter')
 if submit:
  try:
   lat,lon,label=geocode(addr);n=len(st.session_state.orders)+1001;new={'Commande':f'LH-{n}','Ville':addr,'Latitude':lat,'Longitude':lon,'Produit':p,'Étage':fl,'Ascenseur':int(el=='Oui'),'Installation':int(ins=='Oui'),'Début créneau':int(start[:2]),'Fin créneau':int(end[:2])};st.session_state.orders=pd.concat([st.session_state.orders,pd.DataFrame([new])],ignore_index=True);st.success(f'Commande ajoutée : {label}');st.rerun()
  except Exception as e:st.error(str(e))
 st.subheader('Registre des commandes');st.session_state.orders=st.data_editor(st.session_state.orders,use_container_width=True,num_rows='dynamic')
 x,y=st.columns(2)
 with x:
  if st.button('Réinitialiser les 24 commandes fictives'):st.session_state.orders=demo();st.session_state.routes=[];st.session_state.simple_routes=[];st.session_state.optimized_routes=[];st.rerun()
 with y:st.download_button('Exporter CSV',st.session_state.orders.to_csv(index=False).encode(), 'commandes_logihome.csv','text/csv')

with tabs[2]:
 st.subheader('Calcul des tournées sur le réseau routier')
 st.caption("Règle de dispatch : chaque tournée commence à l'entrepôt LOGIHOME. Le dépôt est verrouillé comme origine du calcul OSRM.")
 o=st.session_state.orders
 if len(o)>vans*cap:st.error(f'Capacité insuffisante : {len(o)} commandes / {vans*cap} places.')
 if not st.session_state.depot_validated:
  st.warning("Vérifie l'adresse exacte du dépôt dans la barre latérale avant de lancer les calculs.")
 if st.button('🚀 Calculer les tournées routières',type='primary'):
  if not st.session_state.depot_validated:
   st.error("Le calcul est bloqué : valide d'abord l'adresse de l'entrepôt.")
  elif len(o)>vans*cap:st.error('Augmente la flotte ou sa capacité.')
  else:
   tmp=o.copy()
   tmp['dist_depot']=tmp.apply(lambda z:hav((DEPOT[1],DEPOT[2]),(z.Latitude,z.Longitude)),axis=1)
   tmp=tmp.sort_values('dist_depot').reset_index(drop=True)
   groups=[[] for _ in range(int(vans))]
   for i,(_,row) in enumerate(tmp.iterrows()):
    groups[i%int(vans)].append(row.to_dict())
   simple_results=[];optimized_results=[]
   try:
    bar=st.progress(0)
    active=[(i,stops) for i,stops in enumerate(groups) if stops]
    for k,(i,stops) in enumerate(active):
     # Baseline: ordre d'affectation initial, toujours dépôt -> clients.
     simple=route_trace(stops,mode='simple')
     simple.update({'name':f'Fourgon {i+1}','vehicle_id':i+1})
     # Optimisé: même lot de commandes, ordre de visite réordonné, origine dépôt verrouillée.
     optimized=route_trace(stops,mode='optimized')
     optimized.update({'name':f'Fourgon {i+1}','vehicle_id':i+1})
     simple_results.append(simple);optimized_results.append(optimized)
     bar.progress((k+1)/len(active))
    st.session_state.simple_routes=simple_results
    st.session_state.optimized_routes=optimized_results
    st.session_state.routes=optimized_results
    st.success("Tournées calculées. Chaque fourgon part de l'entrepôt et chaque client possède son tronçon de trajet.")
   except Exception as e:
    st.error(f'Erreur du service routier : {e}. Réessaie dans quelques instants.')
 if st.session_state.optimized_routes:
  rs=st.session_state.optimized_routes
  a,b,c=st.columns(3)
  a.metric('Distance totale optimisée',f"{sum(x['km'] for x in rs):.1f} km")
  b.metric('Temps de conduite estimé',f"{sum(x['min'] for x in rs)/60:.1f} h")
  c.metric('Véhicules mobilisés',len(rs))
  st_folium(route_map(rs,show_legs=True),use_container_width=True,height=530,key='fleet_optimized_map')
  st.subheader('Synthèse par véhicule')
  st.dataframe(pd.DataFrame([{'Véhicule':x['name'],'Départ':'Entrepôt LOGIHOME',
    'Distance (km)':round(x['km'],1),'Temps conduite (min)':round(x['min']),
    'Commandes':len(x['stops'])} for x in rs]),use_container_width=True,hide_index=True)
  st.info("La traçabilité détaillée par client est disponible dans l'onglet « Traçabilité fourgons ».")
 st.caption("L'optimisation de l'ordre des arrêts est réalisée par le moteur de routage OSRM, pas par le modèle IA de durée d'intervention. Le trajet ne revient pas automatiquement au dépôt : il démarre obligatoirement au dépôt et se termine au dernier client.")
with tabs[3]:
 st.subheader('Traçabilité des commandes par fourgon')
 rs=st.session_state.optimized_routes
 if not rs:
  st.info("Calcule d'abord les tournées dans l'onglet « Optimisation flotte ».")
 else:
  vehicle_names=[x['name'] for x in rs]
  chosen=st.selectbox('Sélectionner un fourgon',vehicle_names,key='trace_vehicle')
  selected=next(x for x in rs if x['name']==chosen)
  a,b,c=st.columns(3)
  a.metric('Commandes transportées',len(selected['stops']))
  b.metric('Distance de la tournée',f"{selected['km']:.1f} km")
  c.metric('Temps de conduite',f"{selected['min']:.0f} min")
  st.markdown(f"**Origine obligatoire :** {st.session_state.depot_address}")
  trace_rows=[]
  for leg in selected['legs']:
   s=leg['stop']
   trace_rows.append({'Ordre':leg['order'],'Commande':s['Commande'],'Ville / adresse':s['Ville'],
    'Produit':s['Produit'],'Étage':s['Étage'],'Ascenseur':'Oui' if s['Ascenseur'] else 'Non',
    'Installation':'Oui' if s['Installation'] else 'Non',
    'Créneau':f"{int(s['Début créneau']):02d}:00–{int(s['Fin créneau']):02d}:00",
    'Départ du tronçon':leg['from'],'Distance depuis précédent (km)':round(leg['km'],2),
    'Conduite estimée (min)':round(leg['min'],1)})
  st.dataframe(pd.DataFrame(trace_rows),use_container_width=True,hide_index=True)
  st.subheader('Parcours détaillé du fourgon')
  st_folium(route_map([selected],show_legs=True),use_container_width=True,height=500,key='vehicle_trace_map')
  st.caption("Chaque ligne correspond au segment routier entre le dépôt (pour le premier client) ou le client précédent et le client desservi. La carte et le tableau suivent le même ordre de visite.")
with tabs[4]:
 st.subheader('Comparaison : tournée simple vs tournée optimisée')
 st.write("Cette comparaison n'utilise pas le modèle IA. Elle compare un ordre de visite initial avec un ordre réorganisé par le moteur de routage pour le même lot de commandes et le même dépôt.")
 simple=st.session_state.simple_routes
 optimized=st.session_state.optimized_routes
 if not simple or not optimized:
  st.info("Lance d'abord le calcul des tournées dans « Optimisation flotte » pour générer les scénarios avant/après.")
 else:
  common=[x['name'] for x in optimized if x['name'] in [y['name'] for y in simple]]
  vehicle=st.selectbox('Véhicule à comparer',common,key='compare_vehicle')
  before=next(x for x in simple if x['name']==vehicle)
  after=next(x for x in optimized if x['name']==vehicle)
  delta_km=before['km']-after['km'];delta_min=before['min']-after['min']
  a,b,c=st.columns(3)
  a.metric('Distance simple',f"{before['km']:.1f} km")
  b.metric('Distance optimisée',f"{after['km']:.1f} km",delta=f"{delta_km:+.1f} km",delta_color='inverse')
  c.metric('Écart de distance',f"{(delta_km/before['km']*100):.1f} %" if before['km'] else '—',
           delta='Réduction' if delta_km>0 else ('Augmentation' if delta_km<0 else 'Identique'),
           delta_color='normal' if delta_km>0 else 'inverse')
  st.markdown("#### Avant : ordre initial des commandes")
  st_folium(route_map([before],show_legs=True),use_container_width=True,height=360,key='comparison_before_map')
  st.markdown("#### Après : ordre optimisé par le moteur routier")
  st_folium(route_map([after],show_legs=True),use_container_width=True,height=360,key='comparison_after_map')
  comp=pd.DataFrame([
   {'Indicateur':'Distance routière (km)','Tournée simple':round(before['km'],2),'Tournée optimisée':round(after['km'],2)},
   {'Indicateur':'Temps de conduite (min)','Tournée simple':round(before['min'],1),'Tournée optimisée':round(after['min'],1)}])
  st.dataframe(comp,use_container_width=True,hide_index=True)
  order_before=' → '.join([x['Commande'] for x in before['stops']])
  order_after=' → '.join([x['Commande'] for x in after['stops']])
  st.write("**Ordre initial :** Entrepôt → "+order_before)
  st.write("**Ordre optimisé :** Entrepôt → "+order_after)
  if delta_km>0:st.success(f"Sur ce lot, l'ordre optimisé réduit la distance estimée de {delta_km:.1f} km.")
  elif delta_km<0:st.warning(f"Sur ce lot, le résultat optimisé est plus long de {abs(delta_km):.1f} km. L'optimisation heuristique n'assure pas toujours un gain.")
  else:st.info("Les deux ordres produisent la même distance estimée.")
  st.caption("Comparaison calculée à partir des mêmes commandes affectées au fourgon. Les estimations dépendent des données cartographiques et du serveur OSRM public.")
with tabs[5]:
 st.subheader('Itinéraire personnalisé A → B');
 with st.form('ab'):
  a=st.text_input('Point A – départ',st.session_state.depot_address,disabled=True,help='Le départ est verrouillé sur l’adresse vérifiée de l’entrepôt LOGIHOME.');b=st.text_input('Point B – destination',"Centre commercial O’Parinor, Aulnay-sous-Bois, France");via=st.text_area('Étapes intermédiaires – une adresse par ligne');opt=st.checkbox('Réordonner les étapes intermédiaires',True);go=st.form_submit_button('Calculer le trajet',type='primary')
 if go:
  try:
   addresses=[a]+[x.strip() for x in via.splitlines() if x.strip()]+[b];pts=[];labels=[]
   with st.spinner('Recherche des adresses…'):
    for q in addresses:lat,lon,label=geocode(q);pts.append((lat,lon));labels.append(label)
   with st.spinner('Calcul du trajet routier…'):rt,order=osrm(pts,opt)
   st.metric('Distance routière',f"{rt['distance']/1000:.1f} km");st.metric('Durée estimée',f"{rt['duration']/60:.0f} min");m=folium.Map(location=[pts[0][0],pts[0][1]],zoom_start=11);co=[(lat,lon) for lon,lat in rt['geometry']['coordinates']];folium.PolyLine(co,color='#2563eb',weight=6).add_to(m)
   for i,(lat,lon) in enumerate(pts):folium.Marker([lat,lon],tooltip=f'Étape {i+1}: {labels[i]}').add_to(m)
   st_folium(m,use_container_width=True,height=500,key='ab_route_map');st.subheader('Étapes');st.write(' → '.join(labels[i] for i in order));steps=[]
   for leg in rt.get('legs',[]):
    for s in leg.get('steps',[]):steps.append({'Instruction':f"{s.get('maneuver',{}).get('type','Continuer')} – {s.get('name') or 'Voie non renseignée'}",'Distance (m)':round(s.get('distance',0)),'Durée (min)':round(s.get('duration',0)/60,1)})
   if steps:st.dataframe(pd.DataFrame(steps),use_container_width=True,hide_index=True)
  except Exception as e:st.error(f'Calcul impossible : {e}')
with tabs[6]:
 st.subheader('Évaluation du modèle IA');test=HIST.sample(frac=.25,random_state=9);train=HIST.drop(test.index);x=pd.get_dummies(train[['produit','etage','ascenseur','installation']],columns=['produit']);xt=pd.get_dummies(test[['produit','etage','ascenseur','installation']],columns=['produit']).reindex(columns=x.columns,fill_value=0);m=RandomForestRegressor(n_estimators=150,random_state=42,min_samples_leaf=2).fit(x,train.duree);pa=m.predict(xt);pb=test.produit.map(train.groupby('produit').duree.mean()).to_numpy();ma=mean_absolute_error(test.duree,pa);mb=mean_absolute_error(test.duree,pb);a,b,c=st.columns(3);a.metric('Erreur moyenne – IA',f'{ma:.1f} min',delta='Plus bas = meilleur');b.metric('Référence simple',f'{mb:.1f} min',delta='Baseline');c.metric('Gain d’erreur',f'{mb-ma:+.1f} min',delta='IA vs référence',delta_color='normal' if ma<=mb else 'inverse');st.plotly_chart(px.bar(pd.DataFrame({'Méthode':['Modèle IA','Moyenne simple'],'MAE (min)':[ma,mb]}),x='Méthode',y='MAE (min)',color='Méthode',text_auto='.1f',color_discrete_map={'Modèle IA':'#16a34a' if ma<=mb else '#ef4444','Moyenne simple':'#94a3b8'}),use_container_width=True);z=test.copy();z['Prédiction IA']=pa;st.plotly_chart(px.scatter(z,x='duree',y='Prédiction IA',color='produit',labels={'duree':'Durée réelle simulée','Prédiction IA':'Durée prédite'},title='Prédiction vs durée simulée'),use_container_width=True);st.caption('Jeu de test synthétique : ces résultats ne démontrent pas les performances sur de vraies livraisons.')
with tabs[7]:
 st.subheader('Profil véhicule et restrictions routières');st.write(f'PTAC déclaré : {weight} t · Hauteur : {height} m · Largeur : {width} m · Longueur : {length} m · Marchandises : {cargo}');checks=pd.DataFrame([('Accès routier standard','Pris en compte selon les données routières disponibles'),('Poids / charge par essieu','Non vérifié automatiquement'),('Hauteur / largeur / longueur','Non vérifié automatiquement'),('Tunnels et codes ADR','Non vérifié automatiquement'),('Restrictions marchandises / zones','Non vérifié automatiquement'),('Trafic et fermetures temporaires','Non inclus')],columns=['Contrôle','État']);st.dataframe(checks,use_container_width=True,hide_index=True);st.warning('Le trajet ne doit pas être considéré comme réglementairement autorisé sur la seule base de ce prototype. Les panneaux, arrêtés et restrictions officielles restent prioritaires.');st.markdown('**Évolution possible :** connecter un moteur de routage avec profil petit camion et contraintes de dimensions/poids. GraphHopper documente ces profils et les détails de route (poids maximal, hauteur, accès, marchandises), mais la disponibilité dépend du forfait et de la couverture cartographique.');st.markdown('[Documentation des profils GraphHopper](https://docs.graphhopper.com/guides/map-data-and-routing-profiles) · [API Routing](https://docs.graphhopper.com/openapi/routing)')
st.divider();st.caption('LOGIHOME OPTIMIZER V4 · Données synthétiques · OSRM / OpenStreetMap · Restrictions véhicule non certifiées')

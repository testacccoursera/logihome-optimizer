LOGIHOME OPTIMIZER V3 – DEPLOIEMENT STREAMLIT

Fichiers à téléverser à la racine du dépôt GitHub :
- app.py
- requirements.txt

Configuration Streamlit Community Cloud :
- Repository : votre-compte/logihome-optimizer
- Branch : main
- Main file path : app.py

NOUVEAUTES V3
- Adresse du dépôt modifiable dans la barre latérale.
- Bouton de vérification / géocodage de l'adresse du dépôt.
- Coordonnées du dépôt conservées pendant la session.
- Le calcul des tournées de flotte exige la validation du dépôt.
- Interface modernisée : bandeau, cartes KPI, onglets retravaillés.
- Graphiques multicolores et indicateurs de capacité vert/rouge.
- Point A de l'itinéraire personnalisé prérempli avec l'adresse du dépôt.

IMPORTANT – ADRESSE DU DEPOT
L'application ne connaît pas l'adresse postale réelle du dépôt LOGIHOME. La valeur initiale « Garonor, 93600 Aulnay-sous-Bois, France » localise la zone de Garonor, pas nécessairement le bâtiment ou le quai de LOGIHOME. Remplace-la par l'adresse complète exacte puis clique sur « Vérifier / localiser le dépôt » avant d'optimiser les tournées.

LIMITES TECHNIQUES
- Données de commandes et historique IA fictifs.
- Géocodage via Nominatim et routage via OSRM public ; services soumis à disponibilité et règles d'utilisation.
- OSRM utilise ici un profil voiture standard. Le PTAC, les dimensions, ADR, restrictions de tunnels, zones et marchandises ne sont pas validés automatiquement.
- Aucun trafic temps réel ni garantie réglementaire. Contrôler les restrictions officielles et la signalisation.
- La répartition multi-véhicules reste une heuristique pédagogique, pas un solveur professionnel complet de tournées avec créneaux, charge utile et contraintes véhicules.

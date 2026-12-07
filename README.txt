LOGIHOME OPTIMIZER – V2 académique

DEPLOIEMENT
1. Créer un dépôt GitHub et y déposer app.py et requirements.txt.
2. Sur Streamlit Community Cloud, choisir le dépôt, la branche main et le fichier app.py.
3. Déployer. Aucun Python local n'est nécessaire.

FONCTIONNALITES
- Dashboard avec indicateurs et graphiques.
- Gestion de commandes : ajout par adresse (géocodage OpenStreetMap), suppression et export CSV.
- Prédiction du temps d'intervention par Random Forest entraîné sur un historique synthétique.
- Calcul d'itinéraires routiers via OSRM / OpenStreetMap (pas de lignes droites sur la carte).
- Optimisation pédagogique de l'ordre des arrêts à partir des distances routières.
- Calcul d'itinéraire personnalisé A -> B avec étapes intermédiaires.
- Présentation du profil véhicule et liste de contrôles réglementaires.

LIMITES IMPORTANTES
- Toutes les commandes et données d'entraînement sont fictives.
- OSRM public utilise ici un profil voiture standard. Il ne garantit pas les restrictions de PTAC,
  hauteur, largeur, longueur, ADR, ZFE, horaires de livraison ou travaux.
- Le temps OSRM n'est pas une donnée de trafic en temps réel.
- Le moteur d'optimisation est une heuristique pédagogique, pas un solveur industriel VRP.
- Les services publics OSRM et Nominatim peuvent être limités ou temporairement indisponibles.
- Nominatim doit être utilisé raisonnablement : pas de géocodage massif ni de requêtes répétées.
- Ne pas présenter les routes comme réglementairement autorisées pour un véhicule réel.

POUR UNE VERSION OPERATIONNELLE
Connecter un moteur de routage professionnel acceptant les profils véhicules et restrictions
réglementaires, avec données actualisées, clé API et tests métier. Faire valider les itinéraires
par le responsable transport.

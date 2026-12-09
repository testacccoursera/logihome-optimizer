LOGIHOME OPTIMIZER V4

Mise à jour à partir de la V3.
- Départ dépôt verrouillé pour chaque tournée de flotte.
- Adresse du dépôt obligatoire à valider avant le calcul.
- Traçabilité par fourgon : commandes, ordre de visite, caractéristiques, créneau, distance/temps depuis l'arrêt précédent.
- Carte des segments individuels par client.
- Nouvel onglet Avant / Après : ordre initial vs ordre réordonné par le moteur OSRM, à commandes affectées identiques.
- Comparaison indépendante du modèle IA : l'IA estime la durée d'intervention, elle ne calcule pas les routes.

Installation Streamlit Cloud : remplacer app.py et requirements.txt dans le dépôt GitHub.

Limites :
- OSRM public est un service de démonstration, sans SLA ni trafic temps réel.
- L'optimisation de l'ordre des arrêts est une heuristique de routage, pas une garantie d'optimum mathématique.
- Les commandes de démonstration sont fictives.
- Le calcul commence au dépôt et s'arrête au dernier client ; le retour au dépôt n'est pas ajouté automatiquement.
- Les contraintes poids/dimensions/ADR ne sont pas certifiées.

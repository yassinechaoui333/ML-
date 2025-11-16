#  Estimateur de prix immobilier – Projet ML

Projet universitaire (cours *Machine Learning*) – semestre [X] – 2025  
Auteur(s) : [CHAOUI Yassine ] 

---

##  Résumé
On part d’un jeu de données simple (caractéristiques financières + surface) et on prédit la valeur d’un bien via un modèle *VotingRegressor* (scikit-learn).  
Toute la chaîne est présente : nettoyage, entraînement, évaluation, API REST, interface Streamlit,

---

##  Structure du dépôt
├── data/                 ← fichiers csv 
├── notebooks/            ← EDA + premiers modèles
├── backend/                  ← code Python réutilisable
│   ├── main.py
├── models/               ← modèle entraîné (.pkl)
├── frentend/   
│    ├── indix.html      # Interface web
├── requirements.txt
└── README.md
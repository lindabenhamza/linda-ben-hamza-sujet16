# linda-ben-hamza-sujet16
Description du projet:
Ce projet a pour objectif de reconnaître automatiquement le texte contenu dans des documents scannés (factures, attestations, etc.) et de le convertir en données exploitables.
La problématique est la suivante : comment transformer un document scanné en données structurées, malgré le bruit, l’inclinaison et la diversité des documents ?
Travail réalisé fonctionnalités développées et tâches effectuées
Nous avons développé un programme Python qui suit un pipeline en six étapes : chargement des images et PDF, prétraitement de l’image, reconnaissance du texte par OCR, classification du type de document, extraction des informations (dates, montants, e-mail, CIN, IBAN) et export des résultats en JSON et CSV. Le programme permet de choisir le moteur OCR (Tesseract ou EasyOCR) et de traiter un dossier entier de scans.
Technologies et bibliothèques utilisées
Le projet est écrit en Python. OpenCV et NumPy servent au traitement des images, PyMuPDF à la lecture des PDF, et Tesseract et EasyOCR à la reconnaissance du texte. Les modules standard re, json, csv et argparse servent à l’extraction, à l’export et aux options du programme.
Résultats obtenus : 
 1. Résultat de traitement d'une attestation
![Résultat attestation](résultat%20attestation%20cp.jpeg)

2. Résultat de génération du fichier CSV
![Résultat CSV](résultat%20csv%20cp.jpeg)

 3. Résultat de traitement d'une facture
![Résultat facture](résultat%20facture%20cp.jpeg)

 4. Résultat de génération du fichier JSON
![Résultat JSON](résultat%20json%20capture.jpeg)


Difficultés rencontrées et solutions apportées:
Les scans inclinés et bruités dégradaient la lecture : nous avons ajouté un débruitage et un redressement automatique. Un numéro de CIN était confondu avec un numéro de téléphone, et le total des factures était mal détecté : nous avons corrigé les règles d’extraction et donné la priorité à la ligne « TTC ». Enfin, EasyOCR est lent sans carte graphique : nous avons donc gardé la possibilité d’utiliser Tesseract, plus rapide. 

 partie 2 demandé : 
 
## Partie Intelligence Artificielle

 1/Ce qui relève de l'IA dans le projet
L'IA est utilisée uniquement dans l'étape de reconnaissance du texte (OCR), avec deux modèles **pré-entraînés**. Je n'ai pas entraîné de modèle moi-même. Le reste du programme (prétraitement, classification, extraction) utilise des règles classiques, sans apprentissage automatique.

2/ Algorithme / modèle utilisé
- **Tesseract** : réseau de neurones de type LSTM, qui lit le texte ligne par ligne.
- **EasyOCR** : Deep Learning en deux temps. Il détecte d'abord les zones de texte (CRAFT), puis lit le texte (réseau de type CRNN).

3/Bibliothèques (comme on a dit avant )
Python, OpenCV, NumPy, PyMuPDF, pytesseract (Tesseract) et EasyOCR (PyTorch).

 4/ Dataset et source
Aucun dataset d'entraînement : les modèles ont été entraînés par leurs créateurs (le projet Tesseract et JaidedAI pour EasyOCR) et je ne les ai pas modifiés.
Pour les tests, j'ai généré moi-même 2 documents avec un script Python : une facture et une attestation de travail. Le texte est écrit avec OpenCV (800 × 1100 px), avec une légère inclinaison (+2° et −1,5°) et du bruit pour ressembler à un scan.

 5/Taille et répartition des données
2 documents, utilisés uniquement pour le test. Il n'y a pas de séparation entraînement / validation / test, car il n'y a pas d'entraînement.

6/ Prétraitement
Conversion en niveaux de gris, agrandissement ×2 des petites images, débruitage, redressement automatique de l'inclinaison (de −10° à +10°) et binarisation adaptative (noir et blanc). L'image obtenue est donnée au moteur OCR.

7/ Méthode d'entraînement
Aucune : les modèles pré-entraînés sont utilisés tels quels.

8/ Protocole de test
J'ai lancé les deux moteurs sur les mêmes 2 documents, avec les mêmes paramètres (langues français et anglais). Comme je connais le contenu exact des documents, j'ai vérifié à la main le texte reconnu, le type de document et les informations extraites.

9/ Métriques d'évaluation
- Confiance moyenne de l'OCR, donnée par chaque moteur.
- Type de document correct ou non.
- Justesse des champs extraits (vérification manuelle).

Je n'ai pas calculé de taux d'erreur par caractère (CER) ni par mot (WER).

10/ Résultats obtenus ( j' ai déjà fait au début les résultas et  on a un dossier des résultats et de plus dans la présentation on a fait les résultats  et expliquer ) :

| Document | Type détecté | Confiance Tesseract | Confiance EasyOCR |
|---|---|---|---|
| Facture | facture (correct) | 90,8 % | 87,6 % |
| Attestation | attestation (correct) | 94,8 % | 74,9 % |

Avec Tesseract, toutes les informations des documents de test sont extraites correctement : numéro, date, e-mail, téléphone, total et CIN. Chaque moteur calcule sa confiance à sa façon : les pourcentages sont indicatifs et ne se comparent pas directement.

11/ Limites
- Test sur seulement 2 documents propres et générés, pas sur de vrais scans.
- Pas de mesure chiffrée de la qualité de lecture (CER, WER).
- La classification utilise des mots-clés : un nouveau type de document n'est pas reconnu.
- D'après mon expérience, EasyOCR est lent sans carte graphique.
- Pistes d'amélioration : tester sur de vrais scans et utiliser un modèle NLP (CamemBERT, LayoutLM) pour classer les documents.

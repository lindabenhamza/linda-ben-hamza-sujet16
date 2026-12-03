# linda-ben-hamza-sujet16
Description du projet:
Ce projet a pour objectif de reconnaître automatiquement le texte contenu dans des documents scannés (factures, attestations, etc.) et de le convertir en données exploitables.
La problématique est la suivante : comment transformer un document scanné en données structurées, malgré le bruit, l’inclinaison et la diversité des documents ?
Travail réalisé fonctionnalités développées et tâches effectuées
Nous avons développé un programme Python qui suit un pipeline en six étapes : chargement des images et PDF, prétraitement de l’image, reconnaissance du texte par OCR, classification du type de document, extraction des informations (dates, montants, e-mail, CIN, IBAN) et export des résultats en JSON et CSV. Le programme permet de choisir le moteur OCR (Tesseract ou EasyOCR) et de traiter un dossier entier de scans.
Technologies et bibliothèques utilisées
Le projet est écrit en Python. OpenCV et NumPy servent au traitement des images, PyMuPDF à la lecture des PDF, et Tesseract et EasyOCR à la reconnaissance du texte. Les modules standard re, json, csv et argparse servent à l’extraction, à l’export et aux options du programme.
Résultats obtenus : 
## Résultats obtenus
## Résultats obtenus

### 1. Résultat de traitement d'une attestation

![Résultat attestation](résultat%20attestation%20cp.jpeg)

### 2. Résultat de génération du fichier CSV

![Résultat CSV](résultat%20csv%20cp.jpeg)

### 3. Résultat de traitement d'une facture

![Résultat facture](résultat%20facture%20cp.jpeg)

### 4. Résultat de génération du fichier JSON

![Résultat JSON](résultat%20json%20capture%20jpeg)
Difficultés rencontrées et solutions apportées:
Les scans inclinés et bruités dégradaient la lecture : nous avons ajouté un débruitage et un redressement automatique. Un numéro de CIN était confondu avec un numéro de téléphone, et le total des factures était mal détecté : nous avons corrigé les règles d’extraction et donné la priorité à la ligne « TTC ». Enfin, EasyOCR est lent sans carte graphique : nous avons donc gardé la possibilité d’utiliser Tesseract, plus rapide.

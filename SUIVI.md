# Projet ARTISHOW 97

## Convention du fichier de suivi :
### Semaine x
- **Acteur1 (& Acteur2)**
    - tache 1 : ...
- **Acteur3**
    - tache 2 : ...
    
    etc ...

### Semaine 0   
- **Elias & Ange**
    - Compréhension du sujet : lecture des papiers sur méthode ALCESTE, classification de Reinert 
    - Installation de iramuteq 
    - Implémentation en python du prétraitement du texte
    - Le besoin de discuter du projet avec l'encadrante se fait ressentir

- **Aristide** 
    - installation de  Iramuteq et des bibliothèques 
    - lecture du sujet et du début de la méthode ALCESTE 

- **Candide**
    - ??? (absents)

### Semaine 1 :
- **Ange**
    - Comprehension plus en profondeur de la méthode AFC
    - Commencer l'implémentation si possible

- **Elias**
    - Recherche d'optimisation du prétraitement de texte

- **Candide & Aristide**
    - Recherche de corpus pertinent
        

### Semaine 2 :
- **Ange**
    - Implémentation de méthode AFC en python, dilemme concernant quelle AFC choisir.

- **Elias**
    - Compréhension du papier Alceste, recherche concernant l'AFC.

- **Aristide**
    - relecture de la méthode Alceste et meilleure compréhension
    - implémentation des méthodes de normalisation

### Semaine 3 :
- **Ange**
    - Finalisation de l'AFC par décomposition en valeur singulière dans alceste/test.py. Abandon de l'AFC  par décomposition en valeur propre car pb de dimension.

- **Elias**
    - Recherche sur les possibilités de se separer de spacy et autres bibliothèques : abandon de l'idée car trop volumineux.

- **Candide**
    - Tentative de correction des problèmes d'affichage des mots, familiarisation avec l'algo d'alceste, correction de certaines typos d'annotation du code

- **Aristide**
    - installation des corpus de texte sur le git 
    - identification des axes principaux : détermination des axes qui expliquent le mieux la variance

### Semaine 4 : 
- **Aristide**
    - Détection des groupes potentiels : détection des groupes d'UCE proches

- **Elias**
    - Implémentation d'une nouvelle méthode d'AFC, test de calc_afc

- **Candide**
    - Familiarisation avec la librairie Prince + lecture du papier sur Alceste. Tentative de modification des variables du fichier test.py -> quelques améliorations et meilleure compréhension mais le problème est toujours pas réglé (il viendrait des dépendances ? dans ce cas problèmes -> il va falloir modifier le planning)

- **Ange**
    - En déplacement personnel, absent toute la semaine. Néanmoins des échanges avec le reste du groupe sur quelles types d'AFC privilégier.

### Semaine 5 :
- **Candide**
    - Continuation de la recherche de bugs avec Ange, modifications de paramètres, et gestion de l'affichage sur un fichier à part test_candide.py (obsolète maintenant)

- **Ange**
    - Déveveloppement et finalisation de deux méthodes d'AFC différentes avec Candide. Résultats finaux pertinents, mais différents selon les 2 méthodes utilisées dans test.py

- **Aristide**
    - Nettoyage des données : suppression des données inutiles, tokenisation, suppression des stop words

- **Elias**
    - Papiers sur AFC, et différents types d'affichage tels que WordCloud

### Semaine 6 :
- **Ange**
    - Création d'une interface capable de laisser à l'utilisateur le choix de l'AFC à utiliser pour visualiser son corpus.

- **Candide**
    - Tentative d'installation d'Iramuteq pour vérifier les résultats obtenus, lecture de l'extrèmement longue documentation. Réelle prise de conscience de l'enjeu du projet.
    - Renseignement sur la thèse de Jean Philippe Fauconnier, qui a travaillé sur le jeu Cemantix : permettant de vectoriser des suites de caractères.

- **Aristide**
    - Dans la continuité des choses faites la semaine dernière car quelques difficultés rencontrées : nettoyage des données 

- **Ange et Elias**
    - Prétraitement FONCTIONNEL du corpus sur les textes de l'IA, et du crawl du zevent, et push pour une premiere version de l'app (app.py). On peut dorénavant choisir quel corpus traiter dans une fenetre.

### Semaine 7 :
- **Ange**
    - Utilisation d'une troisieme fonction svg, avec des résultats beaucoup + concluants, notemment avec le corpus IA. Création d'un nouveau fichier dédié aux fonctions utiles (utils2.py), debug et nettoyage du code. En attente d'un merge des deux utils.py et utils2.py avec Elias

- **Candide**
    - Implémentation d'un fichier audio_to_string.py qui, à partir d'un fichier wav, extrait le texte des paroles prononcées.
        -> .wav = volumineux et pas pratique, surtout pour des longs discours : essayer de voir pour traiter des fichiers mp3
        -> ne traite que des audios en anglais
        -> trouver un juste milieu pour séparer sur les points et pas sur les virgules : la façon de parler dépend des gens, mais il faudrait trouver une moyenne qui marche la plupart du temps
    - Recherche d'un exemple de test pour vérifier que l'algorithme qu'on a fonctionne comme il devrait le faire
    - Clonage du dépot de JP Fauconnier et ajout sur le git de son travail
    - Il y a un problème de temporalité sur le fichier de suivi qu'il faudra régler à la prochaine séance

- **Elias**
    - Recherches sur l'affichage, toujours compliqué. Plusieurs algorithme existent mais ne sont pas libres au téléchargement. Essaie de lire le code source Iramuteq, pas à l'aise avec R, donc pas concluant.

- **Aristide**
    - Familiarisation avec Iramuteq et fonctionnment sur le corpus sur l'IA pour savoir si les premiers résultats qu'on obtient sont cohérents avec ce que fait Iramuteq
    - Comprendre la structure de texte que comprend iramuteq 
    - éxécution sur le corpus sur l'IA 
    
### Semaine 8 :
- **Candide**
    - Correction du fichier de suivi
    - Ajout de l'enregistrement dans un fichier .txt de la transcription audio à partir d'un .wav -> pour la semaine prochaine, essayer d'adapter le code pour accepter les .mp3, et la transcription en français
    - Ajout de la vectorisation des mots à partir du fichier embedding_word2vec.py, calculé à partir d'un .bin

- **Ange**
    - Implémentation d'une opition dans le main et l'app pour décreter le nombre de mots utilisés
    - Rédaction du rapport en pdf

- **Aristide**
    - Correction d'erreur sur le traitement des textes sur l'IA sur Iramuteq
    - Exploration des paramètres que l'on peut modifier et qu'il serait intéressant d'implémenter

- **Elias**
    - Absent cette semaine pour raison personnelles, cependant aide à la rédaction du rapport

### Semaine 9 :
- **Ange** 
    -Travaux sur la fluidité de l'interface, une version compatible avec des fichiers mp3 pour faire le lien avec le travail de Candide

- **Aristide** 
    -liste des paramètres que l'on pourrait intégrer en s'inspirant des paramètres d'Iramuteq et temps pour comprendre ce qu'on fait les autres dans leur code lorsque je travaillais sur Iramuteq

- **Candide**
    -renseignement et tests avec la base de données de Cemantix : ce ne sont pas des vecteurs de taille 32 mais de taille 500. Niveau complexité, il sera impossible d'appliquer les kmoyennes sur des vecteurs aussi grands sur un corpus de texte -> approche aléatoire. Pour la semaine prochaine : il faudra tester et voir si on a des résultats cohérents.

- **Elias** 
    -mise en place d'une v4 et d'une v5 : v5 concluante sur l'espacement des mots, algorithme contournant la librairie adjusttext qui ne montre aucun resulat pertinent

### Semaine 10 :
- **Aristide** 
    -séance d'audit/ groupe audité : paleoclimat,secretaryai, variap-5g, audio-deepfake

- **Ange** 
    -séance d'audit

- **Elias** 
    -séance d'audit

- **Candide** 
    - implémentation de la méthode par embedding, implémentation d'un fichier unionfind.py utile dans l'algorithme de CHA : complexité n**2 avec n le nombre de mots après spacy
        -> résultats très prométeurs : reste à réflechir à la visualisation
        -> difficultés à contacter Jean Philippe Fauconnier (j'ai pas trouvé son contact : le mieux que j'ai trouver c'est linkedin et faut payer pour contacter des gens donc pas ouf)
    - Premières observations de résultats concrets : il faut établir des banwords (les prénoms, "homme" entre autres)

### Semaine 11 :
- **Candide**
    - ajout du fichier audio_transcribe_fr_mp3 qui retranscrit des fichiers audio en français à l'aide de whisper

- **Ange** 
    - Amélioration de l'UI/UX pour l'interface, début du poster de présentation

- **Elias** 
    - tests de plusieurs jeux de paramètres, couleurs...

### Semaine 12 :
- **Ange** 
    - modification de l'interface pour mettre le travail de Candide dessus ; on peut désormais browse un fichier mp3 dans l'interface. 

- **Elias** 
    - Recherche de Corpus originaux et pertinents à tester avec les différentes svd.

- **Aristide** 
    - recherche de corpus

- **Candide** 
    - modification de l'algorithme de CHA pour que les centres des classes soient redéfinis à chaque fusion (partie1)

### Semaine 13 :
- **Candide** 
    - modification CHA (partie2)

- **Ange** 
    - ajoout d'un paramètre de langues pour traiter les fichiers dans l'interface, debug de la prise en compte d'un seul fichier texte.

- **Aristide**
    - réalisation de l'affiche 

### Semaine 14 :
- **Candide**
    - debuggage de la méthode Cemantix
    - intégration de la méthode au code principal, adaptation du format des données renvoyées
    - téléchargements de fichier audio pour la création d'un corpus audio

- **Aristide 
    - visio avec l'encadrante et le reste du groupe
    - préparation de la présentation finale pour jeudi 





## Idéés
- Réfléchir à une version en 3D
- Réfléchir à appliquer ca à discours audio
- Faire des résumés
- Mettre en place le dendogramme



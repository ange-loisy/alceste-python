import whisper

# Pour compiler ce code il faut avoir installé whisper (et peut être ffmpeg, à vérifier): pip install openai-whisper

path = "/home/candide/Téléchargements/" # à remplacer par votre propre chemin

def audio_transcribe_fr_mp3 () :
    print("donne le nom du fichier au format mp3")
    nom = input()
    fichier_audio = path + nom + ".mp3"
    modele = whisper.load_model("small")
    resultat = modele.transcribe(fichier_audio, language="fr")
    f = open(path+nom+".txt","w")
    f.write(resultat["text"])
    f.close
    return resultat["text"]

audio_transcribe_fr_mp3()
import whisper


def treatment_mp3(mp3_path):
    fichier_audio = mp3_path
    modele = whisper.load_model("small")
    resultat = modele.transcribe(fichier_audio, language="fr")
    f = open(mp3_path+".txt","w")
    f.write(resultat["text"])
    f.close
    return resultat["text"]
import os
import sys
import argparse
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import utils
import contextlib
import io

def load_corpus_from_path(path, language="English"):
    """
    Charge le corpus depuis un chemin qui peut être soit un dossier,
    soit un fichier texte (.txt par exemple). 
    - Si c'est un dossier : on appelle utils.clean_corpus(path), 
      qui itère sur tous les .txt/.json/.weechatlog du dossier.
    - Si c'est un fichier : on appelle utils.clean_corpus(path) 
      (qui gère désormais un unique fichier .txt contenant des documents séparés par "****" ou un JSON).
    """
    print("language choisie :", language)
    if os.path.isdir(path):
        print(f"Loading corpus from folder: {path}")
        corpus, _ = utils.clean_corpus(path, language=language)
        return corpus
    elif os.path.isfile(path):
        print(f"Loading corpus from file: {path}")
        corpus, _ = utils.clean_corpus(path, language=language)
        return corpus
    else:
        print("The selected path is neither a directory nor a file.")
        return None

def parse_arguments():
    parser = argparse.ArgumentParser(description="SVD Processing Interface")
    parser.add_argument("--path", help="Path to a folder or file to load corpus")
    parser.add_argument("--function", choices=["process_svd", "process_svd_v2", "process_svd_v3", "process_svd_v4", "process_svd_v5"],
                        help="SVD processing function to run")
    parser.add_argument("--max-words", type=int, default=100, 
                        help="Maximum number of words to process")
    return parser.parse_args()

def run_selected_function(function_name, corpus, max_words):
    if function_name == "process_svd":
        utils.process_svd(corpus, max_words)
    elif function_name == "process_svd_v2":
        utils.process_svd_v2(corpus, max_words)
    elif function_name == "process_svd_v3":
        utils.process_svd_v3(corpus, max_words)
    elif function_name == "process_svd_v4":
        utils.process_svd_v4(corpus, max_words, q=0.75, expo=2)
    elif function_name == "process_svd_v5":
        utils.process_svd_v5(corpus,
                             max_mots=200,
                             q=0.5,
                             expo=1.4,
                             n_iter=500,        # on boucle moins souvent
                             shift_frac=0.002)

def create_interface():
    root = tk.Tk()
    root.title("SVD Processing Interface")
    root.geometry("550x550")  # Ajusté pour un peu plus de hauteur
    root.configure(bg="#F0F0F0")  # Fond gris clair

    # --- Couleurs, polices, styles ---
    bg_color = "#F0F0F0"
    text_color = "#333333"
    entry_bg_color = "#FFFFFF"
    entry_fg_color = "#000000"
    button_bg_color = "#0078D4"      # Accent bleu
    button_fg_color = "#FFFFFF"
    button_active_bg_color = "#005A9E"  # Bleu plus foncé
    border_color = "#CCCCCC"

    font_family = "Segoe UI"  # Si indisponible : Arial
    try:
        root.option_add("*Font", (font_family, 10))
    except tk.TclError:
        font_family = "Arial"
        root.option_add("*Font", (font_family, 10))

    header_font = (font_family, 12, "bold")
    label_font = (font_family, 10)
    button_font = (font_family, 10, "bold")
    entry_font = (font_family, 10)

    # --- Style ttk pour Combobox ---
    style = ttk.Style(root)
    style.theme_use('clam')  # Permet plus de personnalisation
    style.configure("TCombobox",
                    fieldbackground=entry_bg_color,
                    foreground=entry_fg_color,
                    selectbackground=button_bg_color,
                    selectforeground=button_fg_color,
                    font=entry_font,
                    padding=(5, 4))
    style.map("TCombobox",
              fieldbackground=[('readonly', entry_bg_color)],
              foreground=[('readonly', entry_fg_color)],
              selectbackground=[('readonly', button_bg_color)],
              selectforeground=[('readonly', button_fg_color)],
              bordercolor=[('focus', button_bg_color), ('!focus', border_color)],
              relief=[('focus', 'solid'), ('!focus', 'solid')])
    style.configure('TCombobox.downarrow', background=button_bg_color, relief='flat')
    style.map('TCombobox.downarrow', background=[('active', button_active_bg_color)])

    # --- Cadre principal ---
    main_frame = tk.Frame(root, bg=bg_color, padx=20, pady=20)
    main_frame.pack(expand=True, fill=tk.BOTH)

    # --- Sélection de la fonction ---
    tk.Label(main_frame, text="Choose a processing function:", font=header_font, bg=bg_color, fg=text_color).pack(pady=(0, 10), anchor="w")
    selected_function = tk.StringVar(value="process_svd")
    dropdown_function = ttk.Combobox(main_frame, textvariable=selected_function, state="readonly", width=40)
    dropdown_function['values'] = ("process_svd", "process_svd_v2", "process_svd_v3", "process_svd_v4", "process_svd_v5")
    dropdown_function.pack(pady=(0, 15), fill=tk.X, ipady=2)

    # --- Sélection de la langue ---
    tk.Label(main_frame, text="Language:", font=header_font, bg=bg_color, fg=text_color).pack(pady=(0, 10), anchor="w")
    language_var = tk.StringVar(value="English")
    language_dropdown = ttk.Combobox(main_frame, textvariable=language_var, state="readonly", width=40)
    language_dropdown['values'] = ("English", "French")
    language_dropdown.pack(pady=(0, 15), fill=tk.X, ipady=2)

    # --- Sélection du chemin (fichier ou dossier) ---
    tk.Label(main_frame, text="Select a file or folder (custom corpus):", font=header_font, bg=bg_color, fg=text_color).pack(pady=(10, 10), anchor="w")
    
    path_frame = tk.Frame(main_frame, bg=bg_color)
    path_frame.pack(fill=tk.X, pady=(0,5))

    custom_path_var = tk.StringVar()
    entry_custom_path = tk.Entry(path_frame, textvariable=custom_path_var, width=35, font=entry_font,
                                 bg=entry_bg_color, fg=entry_fg_color, relief="solid", borderwidth=1,
                                 insertbackground=text_color)
    entry_custom_path.pack(side=tk.LEFT, expand=True, fill=tk.X, ipady=5, padx=(0,10))

    def browse_file():
        selected_file = filedialog.askopenfilename(
            title="Select a File (txt, json, weechatlog)",
            filetypes=[("Text files", "*.txt"), ("JSON files", "*.json"), ("Weechat logs", "*.weechatlog"), ("All files", "*.*")]
        )
        if selected_file:
            custom_path_var.set(selected_file)

    def browse_folder():
        selected_dir = filedialog.askdirectory(title="Select a Folder")
        if selected_dir:
            custom_path_var.set(selected_dir)

    browse_file_button = tk.Button(path_frame, text="Browse File...", command=browse_file, font=button_font,
                                   bg=button_bg_color, fg=button_fg_color, relief="flat",
                                   activebackground=button_active_bg_color, activeforeground=button_fg_color,
                                   padx=10, pady=5)
    browse_file_button.pack(side=tk.LEFT)

    browse_folder_button = tk.Button(path_frame, text="Browse Folder...", command=browse_folder, font=button_font,
                                     bg=button_bg_color, fg=button_fg_color, relief="flat",
                                     activebackground=button_active_bg_color, activeforeground=button_fg_color,
                                     padx=10, pady=5)
    browse_folder_button.pack(side=tk.LEFT, padx=(5,0))

    # --- Nombre max de mots ---
    tk.Label(main_frame, text="Maximum number of words:", font=header_font, bg=bg_color, fg=text_color).pack(pady=(15, 10), anchor="w")
    max_words_var = tk.StringVar(value="100")
    entry_max_words = tk.Entry(main_frame, textvariable=max_words_var, width=10, font=entry_font,
                               bg=entry_bg_color, fg=entry_fg_color, relief="solid", borderwidth=1,
                               insertbackground=text_color, justify=tk.CENTER)
    entry_max_words.pack(pady=(0, 20), ipady=5)

    # --- Séparateur pour section MP3 ---
    separator = tk.Frame(main_frame, height=2, bg=border_color)
    separator.pack(fill=tk.X, pady=(10, 20))
    
    tk.Label(main_frame, text="MP3 File Processing:", font=header_font, bg=bg_color, fg=text_color).pack(pady=(0, 10), anchor="w")
    
    mp3_path_frame = tk.Frame(main_frame, bg=bg_color)
    mp3_path_frame.pack(fill=tk.X, pady=(0, 10))

    mp3_path_var = tk.StringVar()
    entry_mp3_path = tk.Entry(mp3_path_frame, textvariable=mp3_path_var, width=35, font=entry_font,
                              bg=entry_bg_color, fg=entry_fg_color, relief="solid", borderwidth=1,
                              insertbackground=text_color)
    entry_mp3_path.pack(side=tk.LEFT, expand=True, fill=tk.X, ipady=5, padx=(0,10))

    def browse_mp3():
        selected = filedialog.askopenfilename(
            title="Select an MP3 File",
            filetypes=[("MP3 files", "*.mp3"), ("All files", "*.*")]
        )
        if selected:
            mp3_path_var.set(selected)

    browse_mp3_button = tk.Button(mp3_path_frame, text="Browse MP3", command=browse_mp3, font=button_font,
                                  bg=button_bg_color, fg=button_fg_color, relief="flat",
                                  activebackground=button_active_bg_color, activeforeground=button_fg_color,
                                  padx=10, pady=5)
    browse_mp3_button.pack(side=tk.LEFT)

    # --- Bouton "Run Analysis" ---
    def on_run():
        mp3_path = mp3_path_var.get().strip()
        corpus_path = custom_path_var.get().strip()
        language = language_var.get()
        
        # Vérifications de base
        if mp3_path and corpus_path:
            messagebox.showerror("Error", "Please select either an MP3 file OR a file/folder for the corpus, not both.")
            return
        elif not mp3_path and not corpus_path:
            messagebox.showerror("Error", "Please select either an MP3 file or a file/folder for the corpus.")
            return
        
        loading_label = tk.Label(main_frame, text="Processing...", font=(font_family, 10, "italic"), fg=button_bg_color, bg=bg_color)
        loading_label.pack(pady=5)
        root.update_idletasks()

        try:
            if mp3_path:
                # Traitement MP3
                if not os.path.exists(mp3_path):
                    messagebox.showerror("Error", "The selected MP3 file does not exist.")
                    return
                utils.treatment_mp3(mp3_path)
            else:
                # Traitement du corpus (fichier ou dossier)
                try:
                    max_words = int(max_words_var.get())
                    if max_words <= 0:
                        raise ValueError("Max words must be positive")
                except ValueError as e:
                    messagebox.showerror("Error", f"Invalid max words value: {str(e)}")
                    return
                    
                corpus = load_corpus_from_path(corpus_path, language=language)
                if corpus is None or len(corpus) == 0:
                    messagebox.showerror("Error", "Failed to load corpus from the selected file/folder.")
                    return
                
                run_selected_function(selected_function.get(), corpus, max_words)
        except Exception as e:
            messagebox.showerror("Error", f"An error occurred during processing: {str(e)}")
        finally:
            loading_label.destroy()

    run_button = tk.Button(main_frame, text="Run Analysis", command=on_run, font=button_font,
                           bg=button_bg_color, fg=button_fg_color, relief="flat",
                           activebackground=button_active_bg_color, activeforeground=button_fg_color,
                           padx=20, pady=8)
    run_button.pack(pady=(10, 0), fill=tk.X)

    # Centrer la fenêtre à l'écran
    root.update_idletasks()
    window_width = root.winfo_width()
    window_height = root.winfo_height()
    screen_width = root.winfo_screenwidth()
    screen_height = root.winfo_screenheight()
    x_cordinate = int((screen_width/2) - (window_width/2))
    y_cordinate = int((screen_height/2) - (window_height/2))
    root.geometry(f"{window_width}x{window_height}+{x_cordinate}+{y_cordinate-20}")

    root.mainloop()

if __name__ == "__main__":
    # Si invocation en ligne de commande, on peut récupérer argv (optionnel)
    args = parse_arguments()
    if args.path and args.function:
        # Exemple d'utilisation en CLI : 
        # python script.py --path /chemin/vers/corpus --function process_svd --max-words 100
        corpus = load_corpus_from_path(args.path)
        if corpus is not None:
            run_selected_function(args.function, corpus, args.max_words)
    else:
        # Sinon, on lance l'interface graphique
        create_interface()


def main():
    args = parse_arguments()
    if args.path or args.function:
        if args.path:
            corpus = load_corpus_from_path(args.path)
            if not corpus:
                print("Failed to load corpus from the provided folder.")
                sys.exit(1)
        else:
            print("No folder path provided. Exiting command-line mode.")
            sys.exit(1)
        function_to_run = args.function if args.function else "process_svd"
        max_words = args.max_words
        print(f"Running {function_to_run} on the provided corpus with max_words={max_words}...")
        run_selected_function(function_to_run, corpus, max_words)
    else:
        create_interface()

if __name__ == "__main__":
    main()
    main()

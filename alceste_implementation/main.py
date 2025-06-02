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

def load_corpus_from_path(path):
    if os.path.isdir(path):
        print(f"Loading corpus from folder: {path}")
        corpus, _ = utils.clean_corpus(path)
        return corpus
    else:
        print("The selected path is not a directory.")
        return None

def parse_arguments():
    parser = argparse.ArgumentParser(description="SVD Processing Interface")
    parser.add_argument("--path", help="Path to a folder to load corpus")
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
    max_mots=150,
    q=0.75,
    expo=1.5,
    n_iter=20,        # on boucle moins souvent
    shift_frac=0.0005)

def create_interface():
    root = tk.Tk()
    root.title("SVD Processing Interface")
    root.geometry("550x500")  # Adjusted size for better spacing
    root.configure(bg="#F0F0F0")  # Light gray background

    # --- Theme Colors and Fonts ---
    bg_color = "#F0F0F0"
    text_color = "#333333"
    entry_bg_color = "#FFFFFF"
    entry_fg_color = "#000000"
    button_bg_color = "#0078D4" # Blue accent
    button_fg_color = "#FFFFFF"
    button_active_bg_color = "#005A9E" # Darker blue
    border_color = "#CCCCCC"

    font_family = "Segoe UI"  # Fallback to Arial if Segoe UI is not available
    try:
        root.option_add("*Font", (font_family, 10))
    except tk.TclError:
        font_family = "Arial"
        root.option_add("*Font", (font_family, 10))

    header_font = (font_family, 12, "bold")
    label_font = (font_family, 10)
    button_font = (font_family, 10, "bold")
    entry_font = (font_family, 10)

    # --- ttk Style for Combobox ---
    style = ttk.Style(root)
    style.theme_use('clam') # A theme that allows more customization for ttk widgets

    style.configure("TCombobox",
                    fieldbackground=entry_bg_color,
                    foreground=entry_fg_color,
                    selectbackground=button_bg_color, # Color for selected item in dropdown
                    selectforeground=button_fg_color,
                    font=entry_font,
                    padding=(5, 4)) # Internal padding for combobox text area
    style.map("TCombobox",
              fieldbackground=[('readonly', entry_bg_color)],
              foreground=[('readonly', entry_fg_color)],
              selectbackground=[('readonly', button_bg_color)],
              selectforeground=[('readonly', button_fg_color)],
              bordercolor=[('focus', button_bg_color), ('!focus', border_color)],
              relief=[('focus', 'solid'), ('!focus', 'solid')]) # Ensure border is visible

    # To style the dropdown arrow (somewhat limited without custom images)
    style.configure('TCombobox.downarrow', background=button_bg_color, relief='flat')
    style.map('TCombobox.downarrow', background=[('active', button_active_bg_color)])


    # --- Main Content Frame ---
    main_frame = tk.Frame(root, bg=bg_color, padx=20, pady=20)
    main_frame.pack(expand=True, fill=tk.BOTH)

    # --- Function Selection ---
    tk.Label(main_frame, text="Choose a processing function:", font=header_font, bg=bg_color, fg=text_color).pack(pady=(0, 10), anchor="w")
    selected_function = tk.StringVar(value="process_svd")
    dropdown_function = ttk.Combobox(main_frame, textvariable=selected_function, state="readonly", width=40) # ttk.Combobox
    dropdown_function['values'] = ("process_svd", "process_svd_v2", "process_svd_v3", "process_svd_v4", "process_svd_v5")
    dropdown_function.pack(pady=(0, 15), fill=tk.X, ipady=2) # ipady for internal padding

    # --- Corpus Path Selection ---
    tk.Label(main_frame, text="Select a folder (custom corpus):", font=header_font, bg=bg_color, fg=text_color).pack(pady=(10, 10), anchor="w")
    
    path_frame = tk.Frame(main_frame, bg=bg_color)
    path_frame.pack(fill=tk.X, pady=(0,5))

    custom_path_var = tk.StringVar()
    entry_custom_path = tk.Entry(path_frame, textvariable=custom_path_var, width=35, font=entry_font,
                                 bg=entry_bg_color, fg=entry_fg_color, relief="solid", borderwidth=1,
                                 insertbackground=text_color) # Cursor color
    entry_custom_path.pack(side=tk.LEFT, expand=True, fill=tk.X, ipady=5, padx=(0,10)) # ipady for height

    def browse_path():
        selected = filedialog.askdirectory(title="Select a Folder")
        if selected:
            custom_path_var.set(selected)

    browse_button = tk.Button(path_frame, text="Browse...", command=browse_path, font=button_font,
                              bg=button_bg_color, fg=button_fg_color, relief="flat",
                              activebackground=button_active_bg_color, activeforeground=button_fg_color,
                              padx=10, pady=5)
    browse_button.pack(side=tk.LEFT)
    
    # --- Max Words Input ---
    tk.Label(main_frame, text="Maximum number of words:", font=header_font, bg=bg_color, fg=text_color).pack(pady=(15, 10), anchor="w")
    max_words_var = tk.StringVar(value="100")
    entry_max_words = tk.Entry(main_frame, textvariable=max_words_var, width=10, font=entry_font,
                               bg=entry_bg_color, fg=entry_fg_color, relief="solid", borderwidth=1,
                               insertbackground=text_color, justify=tk.CENTER)
    entry_max_words.pack(pady=(0, 20), ipady=5) # ipady for height

    # --- MP3 File Processing Section ---
    # Separator line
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

    # --- Run Button ---
    def on_run():
        mp3_path = mp3_path_var.get().strip()
        corpus_path = custom_path_var.get().strip()
        
        # Check which type of processing to perform
        if mp3_path and corpus_path:
            messagebox.showerror("Error", "Please select either an MP3 file OR a folder, not both.")
            return
        elif not mp3_path and not corpus_path:
            messagebox.showerror("Error", "Please select either an MP3 file or a folder.")
            return
        
        # Simple loading/processing indicator
        loading_label = tk.Label(main_frame, text="Processing...", font=(font_family, 10, "italic"), fg=button_bg_color, bg=bg_color)
        loading_label.pack(pady=5)
        root.update_idletasks()

        try:
            if mp3_path:
                # Process MP3 file
                if not os.path.exists(mp3_path):
                    messagebox.showerror("Error", "The selected MP3 file does not exist.")
                    return
                utils.treatment_mp3(mp3_path)
            else:
                # Process corpus
                try:
                    max_words = int(max_words_var.get())
                    if max_words <= 0:
                        raise ValueError("Max words must be positive")
                except ValueError as e:
                    messagebox.showerror("Error", f"Invalid max words value: {str(e)}")
                    return
                    
                corpus = load_corpus_from_path(corpus_path)
                if corpus is None or len(corpus) == 0:
                    messagebox.showerror("Error", "Failed to load corpus from the selected folder.")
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

    # Center the window
    root.update_idletasks()
    window_width = root.winfo_width()
    window_height = root.winfo_height()
    screen_width = root.winfo_screenwidth()
    screen_height = root.winfo_screenheight()
    x_cordinate = int((screen_width/2) - (window_width/2))
    y_cordinate = int((screen_height/2) - (window_height/2))
    root.geometry(f"{window_width}x{window_height}+{x_cordinate}+{y_cordinate-20}") # Move up slightly

    root.mainloop()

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

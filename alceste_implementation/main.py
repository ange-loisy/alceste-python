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
    elif os.path.isfile(path):
        ext = os.path.splitext(path)[1].lower()
        print(f"Loading corpus from file: {path}")
        if ext == ".json":
            words = utils.get_words_from_json(path)
            return [" ".join(words)]
        elif ext == ".weechatlog":
            text = utils.extract_chat_messages(path)
            return [text]
        elif ext == ".txt":
            try:
                with open(path, "r", encoding="utf-8") as f:
                    return [f.read()]
            except Exception as e:
                print(f"Error loading file {path}: {e}")
                return None
        else:
            print("Unsupported file type. Supported: .json, .weechatlog, .txt")
            return None
    else:
        print("The path is not a valid file or directory.")
        return None

def parse_arguments():
    parser = argparse.ArgumentParser(description="SVD Processing Interface")
    parser.add_argument("--path", help="Path to a file or folder to load corpus")
    parser.add_argument("--function", choices=["process_svd", "process_svd_v2", "process_svd_v3"],
                        help="SVD processing function to run")
    return parser.parse_args()

def run_selected_function(function_name, corpus):
    if function_name == "process_svd":
        utils.process_svd(corpus)
    elif function_name == "process_svd_v2":
        utils.process_svd_v2(corpus)
    elif function_name == "process_svd_v3":
        utils.process_svd_v3(corpus)

def create_interface():
    root = tk.Tk()
    root.title("SVD Processing Interface")

    tk.Label(root, text="Choose a processing function:").pack(pady=5)
    selected_function = tk.StringVar(value="process_svd")
    dropdown_function = ttk.Combobox(root, textvariable=selected_function, state="readonly")
    dropdown_function['values'] = ("process_svd", "process_svd_v2", "process_svd_v3")
    dropdown_function.pack(pady=5)
    
    tk.Label(root, text="Select a file or folder (custom corpus):").pack(pady=5)
    custom_path_var = tk.StringVar()
    entry_custom_path = tk.Entry(root, textvariable=custom_path_var, width=50)
    entry_custom_path.pack(pady=5)
    
    def browse_path():
        choice = messagebox.askyesno("Choose Input Type", "Do you want to select a folder? (No for file)")
        if choice:
            selected = filedialog.askdirectory(title="Select Folder")
        else:
            selected = filedialog.askopenfilename(title="Select File", 
                                                  filetypes=[("Text Files", "*.txt"), 
                                                             ("JSON Files", "*.json"),
                                                             ("Weechat Logs", "*.weechatlog")])
        if selected:
            custom_path_var.set(selected)
    
    tk.Button(root, text="Browse...", command=browse_path).pack(pady=5)
    
    def on_run():
        path = custom_path_var.get().strip()
        if not path:
            messagebox.showerror("Error", "Please select a file or folder.")
            return
        corpus = load_corpus_from_path(path)
        if corpus is None or len(corpus) == 0:
            messagebox.showerror("Error", "Failed to load corpus from the provided path.")
            return
        run_selected_function(selected_function.get(), corpus)
    
    tk.Button(root, text="Run", command=on_run).pack(pady=10)
    root.mainloop()

def main():
    args = parse_arguments()
    if args.path or args.function:
        if args.path:
            corpus = load_corpus_from_path(args.path)
            if not corpus:
                print("Failed to load corpus from the provided path.")
                sys.exit(1)
        else:
            print("No custom path provided. Exiting command-line mode.")
            sys.exit(1)
        function_to_run = args.function if args.function else "process_svd"
        print(f"Running {function_to_run} on the provided corpus...")
        run_selected_function(function_to_run, corpus)
    else:
        create_interface()

if __name__ == "__main__":
    main()



#!/usr/bin/env python3
"""Entry point: python3 main.py"""
from gui import App
import tkinter as tk

if __name__ == '__main__':
    root = tk.Tk(); App(root); root.mainloop()

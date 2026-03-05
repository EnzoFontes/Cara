"""Helper script: opens a pywebview window. Launched as a subprocess by main.py."""
import sys
import webview

url = sys.argv[1] if len(sys.argv) > 1 else "https://www.mcdonalds.com.br/trabalhe-conosco"
webview.create_window("Gari", url, width=1000, height=700)
webview.start()

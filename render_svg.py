"""Render fig_arch.svg to PDF (vector) and PNG (preview) with Chromium."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
from playwright.sync_api import sync_playwright
svg = open(os.path.join(HERE, "fig_arch.svg")).read()
W, H = 1400, 606
html = f"""<html><head><style>@page{{size:{W}px {H}px;margin:0}} html,body{{margin:0;padding:0;background:#fff}}</style></head>
<body>{svg}</body></html>"""
with sync_playwright() as p:
    b = p.chromium.launch(); pg = b.new_page(viewport={"width": W, "height": H}, device_scale_factor=2)
    pg.set_content(html); pg.wait_for_timeout(300)
    pg.screenshot(path=os.path.join(HERE, "fig_arch_preview.png"), full_page=False)
    pg.pdf(path=os.path.join(HERE, "fig_arch.pdf"), width=f"{W}px", height=f"{H}px", print_background=True, margin={"top": "0", "bottom": "0", "left": "0", "right": "0"})
    b.close()
print("rendered")

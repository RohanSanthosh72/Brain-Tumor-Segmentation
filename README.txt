BITS F459 Computer Vision, Term-I sample manuscript (CVPR author kit, 2026 release)

Build the PDF:
    pdflatex main && bibtex main && pdflatex main && pdflatex main

Regenerate the architecture figure (fig_arch.pdf) after editing make_svg.py:
    pip install pillow numpy playwright && playwright install chromium
    python make_svg.py && python render_svg.py

Files: main.tex (paper), refs.bib (references), cvpr.sty + ieeenat_fullname.bst (the kit),
fig_arch.pdf/.svg (figure), make_svg.py + render_svg.py (figure generator), img/ (photographs).
Photographs: img/bus.jpg from the yolov5 repository (Apache-2.0); img/street.png is the
Cityscapes frame shipped with mmsegmentation. They stand in for VOC images and for generated images.

This manuscript is a model of structure and figure quality, not of topic. Its text and figure
must not be reused in your own submission.

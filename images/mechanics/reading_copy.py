import pymupdf as pdf
from pathlib import Path
import sys


def export(source, target):
    """Collect the integrated mechanics figures at manuscript scale."""
    labels = {7: 'From wheel contact to a surviving groove',
              8: 'Finite-element displacement and force convergence',
              18: 'H1   Forecasts and smoothing',
              24: 'H2   Changes in spectral shape',
              28: 'H3   Surface history and the joint test',
              30: 'H3   Impulse area and the calibration slope',
              35: 'H1   Cooling, exposure and the memory of earlier passes',
              37: 'H2   Ring mesh and support stiffness',
              38: 'H2   Static displacement and transient tool force',
              39: 'H2   Support reactions and shared impacts',
              40: 'H3   Profile spacing and active encounters',
              41: 'H3   Stock advance and the first pass'}
    toc = []
    with pdf.open(source) as src, pdf.open() as plates:
        for num, title in labels.items():
            page = src[src.resolve_names()[f'figure.{num}']['page']]
            caption, = [b for b in page.get_text('blocks') if b[4].startswith(f'Figure {num}:')]
            blocks = [pdf.Rect(b) for cmd, b in page.get_bboxlog()
                      if cmd == 'fill-path' and b[2]-b[0] > 455 and b[3]-b[1] > 75
                      and b[3] <= caption[1]+1]
            # The native TikZ selection matrix has no white page rectangle.
            # Figures 38 and 40 each have two earlier plots above the added strip.
            last = blocks[-1]
            assert abs(last.y1 - caption[1]) < 12, num
            if num == 30:
                header, = page.search_for("Which contact cases can be paired?")
                top = header.y0 - 3
                assert top < last.y0
            else:
                count = 3 if num in (38, 40) else 2
                panels = blocks[-count:]
                assert len(panels) == count, num
                # A typeset table separates the upper and lower plots in Figure 41.
                spacing = 90 if num == 41 else 10
                assert all(abs(a.y1 - b.y0) < spacing for a, b in zip(panels, panels[1:])), num
                top = panels[0].y0
            crop = pdf.Rect(last.x0-8, top-8, last.x1+8, caption[3]+8)
            assert page.rect.contains(crop), num
            dst = plates.new_page(width=crop.width, height=crop.height)
            dst.show_pdf_page(dst.rect, src, page.number, clip=crop)
            toc.append([1, f'Figure {num}   {title}', len(plates)])
        plates.set_toc(toc)
        plates.set_metadata({'title':'Grinding mechanics and the tests of three hypotheses'})
        plates.save(target, garbage=4, deflate=True)


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[2]
    export(Path(sys.argv[1]) if len(sys.argv)>1 else root/'output/Manuscript.pdf',
           Path(__file__).with_name('Mechanics_plates.pdf'))

"""Research CLI for image OCR and local claim lookup."""
import argparse
from pathlib import Path
import sys
from PIL import Image, ImageOps
from retrieval import ROOT, Retriever

sys.path.insert(0, str(ROOT.parent / 'evidence' / 'vendor'))
import tesserocr


def read(path):
    with Image.open(path) as src:
        image = ImageOps.exif_transpose(src).convert('RGB')
    image.thumbnail((560, 560))
    with tesserocr.PyTessBaseAPI(path=str(ROOT), lang='eng+hin+tel+urd',
                                psm=tesserocr.PSM.SPARSE_TEXT) as api:
        api.SetImage(image)
        return api.GetUTF8Text()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('headline')
    parser.add_argument('image', type=Path)
    args = parser.parse_args()
    text = read(args.image)
    print('Extracted text', text)
    _, scores, refs = Retriever().search([args.headline + ' ' + text[:240]])
    print('Similarity', round(float(scores[0]), 3))
    if scores[0] >= .55:
        print('Related training record, check the original context', refs[0])
    else:
        print('No close match. No verdict inferred.')

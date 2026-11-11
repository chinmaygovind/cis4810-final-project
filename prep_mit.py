"""mit_derived.zip (sam3 colour masks) -> data/mit_det/{train,test}/*.jpg at 640x352 + boxes.json.

Each mask channel (yellow, blue, orange) is split into connected blobs; each blob is one cone box.
Colour ids follow the notebook: 0 blue, 1 yellow, 2 orange. Run: python prep_mit.py data/mit_derived.zip [train] [test]
"""
import io, json, sys, zipfile
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage

W, H, MIN_H = 640, 352, 4                     # boxes shorter than 4 px at this size are dropped
CH2COL = [1, 0, 2]                            # mask channels are yellow, blue, orange


def boxes(mask):
    sx, sy = W / mask.shape[2], H / mask.shape[1]
    out = []
    for ch in range(3):
        lab, _ = ndimage.label(mask[ch] > 0)
        for s in ndimage.find_objects(lab):
            x0, y0, x1, y1 = s[1].start * sx, s[0].start * sy, s[1].stop * sx, s[0].stop * sy
            if y1 - y0 >= MIN_H: out.append([round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1), CH2COL[ch]])
    return out


if __name__ == '__main__':
    z, root = zipfile.ZipFile(sys.argv[1]), Path('data/mit_det')
    for split in sys.argv[2:] or ('train', 'test'):
        (root / split).mkdir(parents=True, exist_ok=True)
        ims = sorted(n for n in z.namelist() if f'mit_derived/{split}/image/' in n and n.endswith('.jpg'))
        labels = {}
        for i, n in enumerate(ims):
            stem = Path(n).stem
            mask = np.load(io.BytesIO(z.read(f'mit_derived/{split}/multicolor_ground_truth/{stem}.npy')))
            labels[stem] = boxes(mask)
            Image.open(io.BytesIO(z.read(n))).convert('RGB').resize((W, H), Image.BILINEAR).save(root / split / f'{stem}.jpg', quality=92)
            if i % 500 == 0: print(split, i, len(ims), flush=True)
        json.dump(labels, open(root / f'{split}.json', 'w'))
        print(split, len(labels), 'images', sum(map(len, labels.values())), 'cones')

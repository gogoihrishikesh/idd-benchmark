"""What differs between the label sets: class names, colours, label remapping and reported scores."""
import numpy as np

from .labels import NAMES26, L3_TO_L2, L3_TO_L1, PALETTE, IGNORE

NAMES16 = ["road", "drivable fallback", "sidewalk", "non-drivable fallback", "person/animal", "rider", "two-wheeler",
           "autorickshaw/car", "large vehicle", "curb/wall", "fence/guard rail", "billboard/sign/light",
           "pole/obstacle", "building/bridge", "vegetation", "sky"]
NAMES7 = ["drivable", "non-drivable", "living things", "vehicles", "road-side objects", "far objects", "sky"]
CITY_NAMES = ["road", "sidewalk", "building", "wall", "fence", "pole", "traffic light", "traffic sign", "vegetation",
              "terrain", "sky", "person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle"]
CITY_IDS = [7, 8, 11, 12, 13, 17, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 31, 32, 33]   # labelIds, in trainId order
CITY_COLOURS = [(128,64,128),(244,35,232),(70,70,70),(102,102,156),(190,153,153),(153,153,153),(250,170,30),
                (220,220,0),(107,142,35),(152,251,152),(70,130,180),(220,20,60),(255,0,0),(0,0,142),(0,0,70),
                (0,60,100),(0,80,100),(0,0,230),(119,11,32)]


def _lut(mapping):
    lut = np.full(256, IGNORE, np.uint8)
    lut[:len(mapping)] = mapping
    return lut


def _palette(colours):
    p = np.zeros((256, 3), np.uint8)
    p[:len(colours)] = colours
    return p


L2_TO_L1 = [L3_TO_L1[L3_TO_L2.index(i)] for i in range(16)]
_first = lambda m: [PALETTE[m.index(i)] for i in range(max(m) + 1)]


class Spec:
    def __init__(self, names, palette, main, merges, lut=None):
        self.names, self.palette, self.main, self.merges, self.lut = names, palette, main, merges, lut
        self.num_classes = len(names)

    def colorize(self, mask):
        return self.palette[mask]

    @property
    def score_keys(self):
        return [self.main, *self.merges]


SPECS = {
    "idd": Spec(NAMES26, PALETTE, "miou26", {"miou16": L3_TO_L2, "miou7": L3_TO_L1}),
    "idd16": Spec(NAMES16, _palette(_first(L3_TO_L2)), "miou16", {"miou7": L2_TO_L1}, _lut(L3_TO_L2)),
    "idd7": Spec(NAMES7, _palette(_first(L3_TO_L1)), "miou7", {}, _lut(L3_TO_L1)),
    "cityscapes": Spec(CITY_NAMES, _palette(CITY_COLOURS), "miou19", {}),
}
SPECS["cityscapes-full"] = SPECS["cityscapes"]        # same classes, original image size


def get(name):
    return SPECS[name]

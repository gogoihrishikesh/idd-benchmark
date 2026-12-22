"""Polygon names -> level3Id (26 classes), from the official AutoNUE anue_labels.py."""
import numpy as np

NAME_TO_L3 = {
    "road": 0, "parking": 1, "drivable fallback": 1, "sidewalk": 2, "rail track": 3, "non-drivable fallback": 3,
    "person": 4, "animal": 4, "rider": 5, "motorcycle": 6, "bicycle": 7, "autorickshaw": 8, "car": 9, "truck": 10,
    "bus": 11, "caravan": 12, "trailer": 12, "train": 12, "vehicle fallback": 12, "curb": 13, "wall": 14, "fence": 15,
    "guard rail": 16, "billboard": 17, "traffic sign": 18, "traffic light": 19, "pole": 20, "polegroup": 20,
    "obs-str-bar-fallback": 21, "building": 22, "bridge": 23, "tunnel": 23, "vegetation": 24, "sky": 25,
    "fallback background": 25, "unlabeled": 255, "ego vehicle": 255, "rectification border": 255,
    "out of roi": 255, "license plate": 255,
}
NAMES26 = ["road", "drivable fallback", "sidewalk", "non-drivable fallback", "person/animal", "rider", "motorcycle",
           "bicycle", "autorickshaw", "car", "truck", "bus", "vehicle fallback", "curb", "wall", "fence",
           "guard rail", "billboard", "traffic sign", "traffic light", "pole", "obs-str-bar fallback", "building",
           "bridge/tunnel", "vegetation", "sky"]
L3_TO_L2 = [0,1,2,3,4,5,6,6,7,7,8,8,8,9,9,10,10,11,11,11,12,12,13,13,14,15]
L3_TO_L1 = [0,0,1,1,2,2,3,3,3,3,3,3,3,4,4,4,4,4,4,4,4,4,5,5,5,6]
NUM_CLASSES, IGNORE = 26, 255

PALETTE = np.zeros((256, 3), np.uint8)
PALETTE[:26] = [(128,64,128),(81,0,81),(244,35,232),(152,251,152),(220,20,60),(255,0,0),(0,0,230),(119,11,32),
    (255,204,54),(0,0,142),(0,0,70),(0,60,100),(136,143,153),(220,190,40),(102,102,156),(190,153,153),
    (180,165,180),(174,64,67),(220,220,0),(250,170,30),(153,153,153),(169,187,214),(70,70,70),(150,100,100),
    (107,142,35),(70,130,180)]
assert len(NAMES26) == len(L3_TO_L2) == len(L3_TO_L1) == NUM_CLASSES


def colorize(mask):
    return PALETTE[mask]

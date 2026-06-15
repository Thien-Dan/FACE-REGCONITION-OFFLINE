import os

DATA_DIR = "DATA"        
INDEX_PATH = "face_index.bin"       
NAME_MAP_PATH = "name_map.pkl"     

SCRFD_MODEL_PATH = "weights/scrfd_10g_bnkps.onnx"
ARCFACE_MODEL_PATH = "weights/w600k_r50.onnx"


IMAGE_SIZE = (112, 112)           
DET_THRESHOLD = 0.5               
MATCH_THRESHOLD = 0.6            
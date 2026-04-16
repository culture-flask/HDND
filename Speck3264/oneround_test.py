import speck as sp
import numpy as np
from os import urandom
diff=(0x0040,0x0000)
keys = np.frombuffer(urandom(8),dtype=np.uint16).reshape(4,-1)
plain0l = np.frombuffer(urandom(2),dtype=np.uint16)
plain0r = np.frombuffer(urandom(2),dtype=np.uint16)
plain1l = plain0l ^ diff[0]
plain1r = plain0r ^ diff[1]
ks = sp.expand_key(keys, 1)
ctdata0l, ctdata0r = sp.encrypt((plain0l, plain0r), ks)
ctdata1l, ctdata1r = sp.encrypt((plain1l, plain1r), ks)
print(ctdata0l ^ ctdata1l)
print(ctdata0r ^ ctdata1r)

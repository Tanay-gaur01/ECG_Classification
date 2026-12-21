"""Run this on a machine with internet access. Downloads MIT-BIH and INCART from PhysioNet
into ./data (about 1 GB for INCART because all 12 leads come in one .dat file)."""
import os

import wfdb

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
wfdb.dl_database("mitdb", os.path.join(root, "mitdb"))
wfdb.dl_database("incartdb", os.path.join(root, "incartdb"))
print("done")

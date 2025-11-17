# Authors: Eduardo Adame, Daniel Csillag, Guilherme Tegoni Goedert
# Cleanup script for removing invalid output files

import os
from pathlib import Path
from tqdm import tqdm
from icecream import ic

base_path = Path(__file__).parent.parent
sinsr_path = base_path.parent / "SinSR"

dataset_base = "LIU4K_v2_valid"

diffs_path = sinsr_path / "masks" / dataset_base
output_path = base_path / "output_sinsr" / dataset_base
valid_fnames = [
    fname.parent.name + "/" + fname.stem
    for fname in diffs_path.resolve().glob("**/*.png")
    if fname.is_file()
]

kernels = [3, 5, 7, 9, 11, 13, 17, 19, 25, 31]

file_ending = "_pred"
keep_ending = [f"_ker{ker}_varmask" for ker in kernels]

c = 0
d = 0
if __name__ == "__main__":
    # Delete all files in the output directory if they are not in the valid_fnames list
    for fname2 in output_path.resolve().glob("**/*.npy"):
        keep = False
        name2 = fname2.parent.name + "/" + fname2.stem
        if name2.endswith(file_ending):
            name2 = name2[: -len(file_ending)]

        for ending in keep_ending:
            if name2.endswith(ending):
                keep = True

        if keep:
            d += 1
            continue

        if fname2.is_file() and name2 not in valid_fnames:
            os.remove(fname2)
            c += 1
        else:
            d += 1

    print(f"Deleted {c} files")
    print(f"Kept {d} files")

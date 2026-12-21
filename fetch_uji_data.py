#!/usr/bin/env python3
"""Fetch the CC-BY UJI Pen Characters v2 files from a pinned public GitHub mirror."""
from __future__ import annotations
import shutil, subprocess, tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
REPO='https://github.com/ahmednabildo/Learning-Robotic-Handwriting-from-Human-Demonstrations.git'
REV='df16388d36733f53c457390c5e25cffec29ce486'
SOURCE=Path('lstm/uji+pen+characters+version+2')

def main():
    out=ROOT/'data'; out.mkdir(exist_ok=True)
    required=['ujipenchars2.txt','uji2.names']
    if all((out/f).exists() for f in required):
        print('UJI raw files already present:',out); return
    with tempfile.TemporaryDirectory(prefix='uji-data-') as temp:
        subprocess.run(['git','clone','--depth','1','--filter=blob:none','--sparse',REPO,temp],check=True)
        subprocess.run(['git','-C',temp,'checkout',REV],check=True)
        subprocess.run(['git','-C',temp,'sparse-checkout','set',str(SOURCE)],check=True)
        for name in required:
            shutil.copyfile(Path(temp)/SOURCE/name,out/name)
    print('Fetched UJI Pen Characters v2 (CC BY 4.0) into',out)
if __name__=='__main__': main()

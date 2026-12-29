#!/bin/bash
# runt.sh EXE HOW : the drawing's own program (or its copy with one statement moved), 2 h, 48 births, two at a time
seq 2001 2048 | xargs -P 8 -I{} ./their_$1.exe 2 {} $2 | sort > out/their_$1_$2.txt

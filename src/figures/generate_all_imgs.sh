#!/bin/bash
# Authors: Eduardo Adame, Daniel Csillag, Guilherme Tegoni Goedert
# Batch script to generate all paper figures

# Generate all images
for i in {1..6}
do
    uv run python -m src.figures.fig$i
done
#!/bin/bash

# Download ClinVar summary file
wget -q https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/variant_summary.txt.gz
gunzip -f variant_summary.txt.gz

echo "Done! File downloaded."

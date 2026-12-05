#!/bin/bash

# Infant FreeSurfer (v8.1.0) infant_recon_all for one T1-weighted scan (Methods 6.11.1).
# Usage: run_infant_freesurfer.sh --t1w_input <T1w.nii.gz> --subjid <id> --age <months>
# Reference: https://surfer.nmr.mgh.harvard.edu/fswiki/infantFS

# set -euo pipefail

# General configuration
stage=1

# Data options
t1w_input="/path/to/sub-01_ses-01_T1w.nii.gz"
subjid="id1"
age=7
# Processed results at $fs_subject_dir/$subjid; use absolute path required by infant_all
subjects_dir="$PWD/exp/mri/ifs_outputs"

. ../utils/parse_options.sh || exit 1

# Export FreeSurfer configuration
export FS_LICENSE=/path/to/freesurfer/license.txt
export FREESURFER_HOME=/path/to/freesurfer/8.1.0 && \
    source $FREESURFER_HOME/SetUpFreeSurfer.sh && \
    echo "Using FreeSurfer 8.1.0 (Subjects: $SUBJECTS_DIR)"

export SUBJECTS_DIR=$subjects_dir
mkdir -p $SUBJECTS_DIR

echo "Using SUBJECTS_DIR: $SUBJECTS_DIR"
echo "Subject: ${subjid}, Age: ${age} months"

# Stage 1: Run infant_recon_all (complete pipeline)
if [ ${stage} -le 1 ]; then
    echo "Stage 1: Running infant_recon_all (complete pipeline)"
    date
    
    if [ ${age} -eq 0 ]; then
        # v8.1.0 does not interpret "--age 0" properly - MUST use --newborn
        infant_recon_all --s ${subjid} --inputfile ${t1w_input} --newborn
        echo "Used --newborn flag (age 0 requires this flag in v8.1.0)"
    else
        infant_recon_all --s ${subjid} --inputfile ${t1w_input} --age ${age}
    fi
    
    date
fi

echo "Pipeline completed: ${subjid}"
echo "Results saved in: ${SUBJECTS_DIR}/${subjid}"

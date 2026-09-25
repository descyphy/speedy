#! /usr/bin/env bash
#
# =============================================================================
# SETUP CHECKLIST
#
# This file ships with blanks. Fill them in before sourcing it, or the
# simulations will not run. Every item below is marked with "# <-- SET THIS".
#
#   1. License setup
#      Add whatever license-server settings your site requires for Virtuoso
#      and Spectre. Without these, 'spectremdl' starts but cannot check out a
#      license, and every simulation fails.
#
#   2. CDS_INST_DIR
#      Virtuoso installation directory. Recommended version: IC 23.1.
#      The PATH entries at the bottom of this file are built from it, so
#      leaving it empty appends bare absolute paths to your PATH instead of
#      Virtuoso's, and 'spectremdl' will not be found.
#
#   3. SPECTRE_HOME
#      Spectre installation directory. Recommended version: 24.1.
#      Same caveat as CDS_INST_DIR.
#
#   4. SPECTRE_SIM_DIR
#      A writable scratch directory with room for simulation data.
#      'ckts/<proj>/ckt.yaml' sets 'sim_dir' to '${SPECTRE_SIM_DIR}/<proj>', so
#      if it is empty the path collapses to '/<proj>' and the run dies with
#      'PermissionError: [Errno 13]' trying to create a directory at the
#      filesystem root.
#
# Machine-specific extras (job schedulers, site scripts, cleanup) belong in
# '.bashrc_patch'. Uncomment the 'source .bashrc_patch' line at the bottom to
# enable it. That file is gitignored, so it never ships with the repo. Note it
# is sourced after the PATH setup, so it cannot be used for items 2 and 3.
#
# When everything is filled in:  source .bashrc
# =============================================================================

# rhel9 setup
export OA_UNSUPPORTED_PLAT=linux_rhel60

# License setup
# <-- SET THIS: add your site's license-server settings here

# Virtuoso options
export SPECTRE_DEFAULTS=-E
export CDS_Netlisting_Mode="Analog"
export CDS_AUTO_64BIT=ALL

# Location of various tools
export CDS_INST_DIR= # <-- SET THIS: Virtuoso install directory
export SPECTRE_HOME= # <-- SET THIS: Spectre install directory
export CDSHOME=${CDS_INST_DIR}

# Python
conda activate speedy
export PYTHON_DIR=$(dirname $(which python))

export PYTHONPATH=""
export PYTHONPATH=${PYTHONPATH}:${PWD}/python_packages

# Thread limits, matching torch.set_num_threads(4) in the agents. Without
# these, each parallel simulation spawns as many BLAS threads as there are
# cores and they contend with one another.
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export VECLIB_MAXIMUM_THREADS=4
export NUMEXPR_NUM_THREADS=4

# Setup library path
export CDS_LIB_DIR=./cadence

# Setup simulation directory
export SPECTRE_SIM_DIR=<path_for_simulation>/simulation # <-- SET THIS: writable scratch directory

# PATH setup
if [ -z $SOURCED ]; then
    # PATH setup
    export PATH_ORIG=${PATH}
    export SOURCED=1
else
    export PATH=${PATH_ORIG}
fi
export PATH=${PATH}:${CDS_INST_DIR}/tools/plot/bin
export PATH=${PATH}:${CDS_INST_DIR}/tools/dfII/bin
export PATH=${PATH}:${CDS_INST_DIR}/tools/bin
export PATH=${PATH}:${SPECTRE_HOME}/bin

# Uncomment it if you need the secret "patch" feature
# source .bashrc_patch

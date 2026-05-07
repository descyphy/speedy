#! /usr/bin/env bash

# rhel9 setup
export OA_UNSUPPORTED_PLAT=linux_rhel60

# License setup


# Virtuoso options
export SPECTRE_DEFAULTS=-E
export CDS_Netlisting_Mode="Analog"
export CDS_AUTO_64BIT=ALL

# Location of various tools
export CDS_INST_DIR=
export SPECTRE_HOME=
export CDSHOME=${CDS_INST_DIR}

# Python
conda activate speedy
export PYTHON_DIR=$(dirname $(which python))

export PYTHONPATH=""
export PYTHONPATH=${PYTHONPATH}:${PWD}/python_packages

# Setup library path
export CDS_LIB_DIR=./cadence

# Setup simulation directory
export SPECTRE_SIM_DIR=<path_for_simulation>/simulation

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

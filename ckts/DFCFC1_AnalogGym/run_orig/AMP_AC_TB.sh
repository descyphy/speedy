#!/bin/bash
#
# ckts/DFCFC1_AnalogGym/run_orig/AMP_AC_TB.sh generated on:
#     May 04 23:13:03 2026

spectremdl -64 \
    -batch AMP_AC_TB.mdl \
    -design AMP_AC_TB.scs \
    -measure AMP_AC_TB.measure \
    =log AMP_AC_TB.log \
    -outdir result \
    +aps +mt -format psfascii +lqtimeout 0 -env ade

echo "'AMP_AC_TB' simulation DONE!" > result/AMP_AC_TB.done
